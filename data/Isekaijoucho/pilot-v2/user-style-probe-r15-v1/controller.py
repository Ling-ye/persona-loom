import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
from persona_data.models import digest, now

data = Path("data/Isekaijoucho/pilot-v2")
workspace = Path("workspace/loom-pilot-v2-r15")
profile_root = data / "user-style-artistic-v1"
plan_path = profile_root / "trial-plan.json"
plan = json.loads(plan_path.read_text())
recipe_id = "custom_strict_v1-pilot-v2-r15"
prefix = recipe_id + ":"
probe = data / "user-style-probe-r15-v1"
judge = data / "calibration-user-criteria-r14-v1"
authorization = data / "teacher-authorization-r15-v1"
assert not probe.exists() and judge.exists()
for name, sha in plan["engine_hashes"].items():
    assert file_hash(name) == sha, name
if not authorization.exists():
    authorization.mkdir()
    write_json(authorization / "receipt.json", {"actor": "human", "recorded_at": now(),
        "verbatim_answer": "授权这批教师调用，继续试样",
        "question": "是否授权将已保存的这批材料发送给现有 gpt-6.1-sol/high 教师服务：6 组匿名候选及其合成对话历史、公开证据，以及含你这两条审美偏好的 12 段新试样生成与审核上下文？",
        "teacher": {"model": "gpt-6.1-sol", "effort": "high"},
        "request_preview_manifest_sha256": file_hash(data / "teacher-request-preview-r15-v1/manifest.json"),
        "trial_plan_sha256": file_hash(plan_path), "judge_pairs": 6, "generation_dialogues": 12,
        "includes_bounded_technical_and_semantic_retries_and_independent_reviews": True})
    write_json(authorization / "manifest.json", {"kind": "human_teacher_batch_authorization",
        "files": {p.name: file_hash(p) for p in sorted(authorization.iterdir())}})
state = json.loads((data / "status.json").read_text())
state.update(previous_controller_pid=state.get("controller_pid"), controller_pid=os.getpid(),
    controller_sha256=file_hash(__file__), status="generating_user_style_probe",
    teacher_batch_authorization=str(authorization), approval_block=None,
    custom_style_judge_output=str(judge), probe_started_at=now(), probe_batches=[])

def save():
    state["recorded_at"] = now()
    write_json(data / "status.json", state)
    write_json(data / "resume-checkpoint.json", state)
    write_json(workspace / "user-style-probe-20261021-state.json", state)

def execute(label, arguments):
    log = workspace / "logs" / ("user-style-20261021-" + label + ".log")
    log.parent.mkdir(exist_ok=True)
    with log.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen(arguments, stdout=stream, stderr=subprocess.STDOUT)
        state.update(worker_running=True, worker_pids=[os.getpid(), child.pid])
        save()
        code = child.wait()
    state["probe_batches"].append({"stage": label, "returncode": code, "log": str(log), "finished_at": now()})
    save()
    print(json.dumps(state["probe_batches"][-1]), flush=True)
    return code

try:
    with Store(workspace, read_only=True) as store:
        assert not [r for r in store.objects("accepted") if r["plan"]["id"].startswith(prefix)]
    generate_code = execute("generate-12", [".venv/bin/persona-loom", "generate", str(workspace),
        "tool/configs/loom-pilot-v2-r15.yaml", "tool/configs/isekaijoucho-pilot-teacher-r8.yaml",
        "--persona-id", "isekaijoucho-pilot-v2-d70a058c897b", "--max-new", "12", "--concurrency", "2",
        "--max-inflight", "2", "--factory-python", "../llama-factory/.venv/bin/python",
        "--model", "../llm-training-assets/models/Qwen3.5-4B"])
    state["status"] = "auditing_user_style_probe"
    audit_code = execute("audit-12", [".venv/bin/persona-loom", "pilot-audit", str(workspace),
        "tool/configs/loom-pilot-v2-r15.yaml", "--target-count", "12", "--factory-python",
        "../llama-factory/.venv/bin/python", "--model", "../llm-training-assets/models/Qwen3.5-4B",
        "--output", str(probe)])
    if audit_code or not probe.exists():
        raise RuntimeError("Probe audit stopped; raw calls and checkpoints remain in workspace")
    report = json.loads((probe / "report.json").read_text())
    with Store(workspace, read_only=True) as store:
        binding = store.get("run_binding", recipe_id)
        ids = {s["id"] for s in plan["generation_probe_slots"]}
        accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith(prefix)]
        assert {r["plan"]["id"] for r in accepted} <= ids
        assert len(accepted) == report["logical_dialogues"]
        write_json(probe / "binding.json", binding)
        write_json(probe / "behavior-pack.json", store.get("behavior", "custom_strict_v1-artistic_v1"))
        write_json(probe / "persona.json", store.get("persona", "isekaijoucho-pilot-v2-d70a058c897b"))
        call_ids = set()
        all_calls = {r["id"]: json.loads(r["payload"]) for r in store.connection.execute(
            "SELECT id,payload FROM objects WHERE kind='teacher_call'")}
        def collect(value):
            if isinstance(value, str) and value in all_calls:
                call_ids.add(value)
            elif isinstance(value, dict):
                for v in value.values():
                    collect(v)
            elif isinstance(value, list):
                for v in value:
                    collect(v)
        for kind in ("generated", "reviewed", "actor_style", "review_provenance", "review_protocol_failure",
                     "dialogue_checkpoint", "suffix_repair", "early_termination", "plan_reuse"):
            rows = [r for r in store.objects(kind) if prefix in json.dumps(r) or binding["id"] in json.dumps(r)]
            write_rows(probe / (kind + ".jsonl"), rows)
            collect(rows)
        collect(accepted)
        for key, call in all_calls.items():
            if binding["id"] in json.dumps(call):
                call_ids.add(key)
        write_rows(probe / "calls.jsonl", [{"id": key, **all_calls[key]} for key in sorted(call_ids)])
        refs = {k for r in accepted for k in r["plan"]["evidence_ids"]}
        write_rows(probe / "evidence.jsonl", [store.get("evidence", k) for k in sorted(refs)])
    assessments = [t["user_custom_style"] for r in read_rows(probe / "turn-reviews.jsonl") for t in r["turns"]]
    result = {"recorded_at": now(), "probe_complete": report["checkpoint_complete"],
        "accepted": report["logical_dialogues"], "target": 12,
        "assistant_turns": sum(r["plan"]["turns"] for r in accepted),
        "hard_rules_unchanged": True, "soft_user_style_assessments": len(assessments),
        "work_connections": dict(Counter(a["work_connection"] for a in assessments)),
        "literary_expression": dict(Counter(a["literary_expression"] for a in assessments)),
        "factory_labels_verified": report["factory_labels_verified"],
        "is_complete_120_release": False, "training_ready": False, "approved_for_formal_expansion": False,
        "same_source_judge": True, "human_review_of_new_probe": False,
        "judge_development_result": json.loads((judge / "report.json").read_text())["new_summary"],
        "teacher_authorization_sha256": file_hash(authorization / "manifest.json"),
        "frozen_trial_plan_sha256": file_hash(plan_path), "generate_returncode": generate_code,
        "stop_after_authorized_probe": True}
    write_json(probe / "style-summary.json", result)
    (probe / "controller.py").write_bytes(Path(__file__).read_bytes())
    for name in plan["engine_hashes"]:
        source = Path(name)
        assert file_hash(source) == plan["engine_hashes"][name]
        (probe / ("engine-" + source.name)).write_bytes(source.read_bytes())
    (probe / "trial-plan.json").write_bytes(plan_path.read_bytes())
    write_json(probe / "manifest.json", {"kind": "user_style_12_dialogue_development_probe",
        "files": {p.name: file_hash(p) for p in sorted(probe.iterdir())}})
    state.update(status="user_style_probe_complete" if report["checkpoint_complete"] else "user_style_probe_incomplete",
        user_style_generated=report["logical_dialogues"], user_style_probe=str(probe), user_style_probe_summary=result,
        next_action="Review development probe and user style alignment before replacing the R14 baseline")
    print(json.dumps(result), flush=True)
except BaseException as exc:
    state.update(status="user_style_probe_stopped_saved", probe_error=str(exc))
    raise
finally:
    state.update(worker_running=False, worker_pids=[], approved_for_expansion=False, training_ready=False)
    save()
