import json
import tempfile
from pathlib import Path

from persona_data.loom.contracts import BehaviorPack, DialogueRecord, UserStyleProfile
from persona_data.loom.prompt_packing import render_prompt
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
from persona_data.loom.user_style import independent_style_cases, judge_user_style
from persona_data.models import digest, now

data = Path("data/Isekaijoucho/pilot-v2")
root = data / "user-style-artistic-v1"
output = data / "teacher-request-preview-r15-v1"
release = Path("data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14")
assert not output.exists()
trial = json.loads((root / "trial-plan.json").read_text())
profile = UserStyleProfile.model_validate_json((root / "profile.json").read_text())
for name, sha in json.loads((root / "manifest.json").read_text())["files"].items():
    assert file_hash(root / name) == sha
for name, sha in trial["engine_hashes"].items():
    assert file_hash(name) == sha
assert verify_release(release).complete
assert file_hash(release / "manifest.json") == trial["release_manifest_sha256"]
bundle = data / "calibration-r14-v2"
pairs = {r["id"]: r for r in read_rows(bundle / "blind-pairs.jsonl")}
mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
sources = {r["id"]: r for r in read_rows(release / "conversations.jsonl")}
selected = independent_style_cases(profile, pairs, mapping, sources)
assert selected == trial["judge_pair_ids"] and len(selected) == 6
requests = []
with Store("workspace/loom-pilot-v2-r15", read_only=True) as store:
    for key in selected:
        class Capture:
            def call(self, purpose, instruction, payload, schema):
                assert purpose == "calibration_judge_user_criteria_v1"
                assert "winner" not in payload and "reason" not in payload
                assert "human_winner" not in str(payload) and "source_pair_id" not in str(payload)
                prompt = render_prompt(instruction, payload, "compact_v1")
                requests.append({"pair_id": key, "purpose": purpose, "instruction": instruction,
                    "data": payload, "prompt_sha256": digest(prompt), "schema": schema.model_json_schema()})
                return None, None, None
        judge_user_style(store, Capture(), DialogueRecord.model_validate(sources[mapping[key]["record_id"]]),
                         pairs[key], profile)
    pack = BehaviorPack.model_validate(store.get("behavior", "custom_strict_v1-artistic_v1"))
    old = BehaviorPack.model_validate(store.get("behavior", "custom_strict_v1"))
    assert pack.model_dump(exclude={"id", "user_style"}) == old.model_dump(exclude={"id", "user_style"})
    plans = [store.get("plan", s["id"]) for s in trial["generation_probe_slots"]]
    materials = [{"plan": p, "behavior": pack.model_dump(mode="json"),
        "evidence": [store.get("evidence", k) for k in p["evidence_ids"]],
        "interactions": [store.get("interaction", k) for k in p["interaction_ids"]],
        "songs": [store.get("song", k) for k in p["song_ids"]]} for p in plans]
    assert len(plans) == 12 and max(p["turns"] for p in plans) == 12
    assert len({p["category"] for p in plans}) == 5
    accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith("custom_strict_v1-pilot-v2-r15:")]
    new_calls = [r for r in store.objects("teacher_call") if r.get("purpose") == "calibration_judge_user_criteria_v1"]
    assert not accepted and not new_calls
    human = json.loads((data / "human-calibration-r14-v2/report.json").read_text())
    assert human["reasons_missing"] == 46
    result = {"kind": "local_request_preview_no_network", "created_at": now(), "network_calls": 0,
        "teacher": {"model": "gpt-6.1-sol", "effort": "high", "backend": "existing configured Codex CLI teacher"},
        "judge_requests": len(requests), "generation_logical_dialogues": len(plans),
        "generation_assistant_turns": sum(p["turns"] for p in plans),
        "scope": "six source/family excluded development pairs and twelve new multiround pilot probes",
        "judge_sent_fields": sorted(requests[0]["data"]), "human_votes_in_prompt": False,
        "human_style_words_in_prompt": [c.user_statement for c in profile.criteria],
        "generation_future_inputs": "Later user turns depend on actual preceding model output; retries and independent reviews are preserved",
        "source_release_unchanged": True, "hard_behavior_rules_unchanged": True,
        "new_generated_dialogues": 0, "new_accepted_dialogues": 0,
        "new_teacher_calls": 0, "approved_for_expansion": False, "training_ready": False,
        "request_approval_required": True, "reason": "Automatic approval rejected external transfer pending explicit permission",
        "engines": trial["engine_hashes"], "profile_manifest_sha256": file_hash(root / "manifest.json")}
    with tempfile.TemporaryDirectory(prefix=".preview-", dir=data) as temporary:
        stage = Path(temporary)
        write_json(stage / "summary.json", result)
        write_rows(stage / "judge-requests.jsonl", requests)
        write_rows(stage / "generation-materials.jsonl", materials)
        (stage / "auditor.py").write_bytes(Path(__file__).read_bytes())
        write_json(stage / "manifest.json", {"kind": "local_teacher_request_preview",
            "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        stage.rename(output)
state = json.loads((data / "status.json").read_text())
state.update(status="awaiting_teacher_transfer_authorization", worker_running=False, worker_pids=[],
    human_feedback_id=human["id"], human_feedback_path=str(data / "human-calibration-r14-v2"),
    previous_human_feedback_path=str(data / "human-calibration-r14-v1"), human_reasons_missing=46,
    human_targeted_explanations_received=2, pending_reason_pair_ids=[],
    user_style_profile=str(root / "profile.json"), user_style_recipe="tool/configs/loom-pilot-v2-r15.yaml",
    user_style_workspace="workspace/loom-pilot-v2-r15", user_style_trial_plan=str(root / "trial-plan.json"),
    user_style_request_preview=str(output), user_style_generated=0,
    approved_for_expansion=False, training_ready=False,
    next_action="Await explicit permission for this frozen teacher request batch; local work and source release preserved",
    approval_block={"action": "Send six calibration pair contexts and twelve pilot generation contexts to configured gpt-6.1-sol/high teacher",
                    "reason": "Automatic review requires explicit external transfer authorization for this batch",
                    "no_retry_or_alternate_route": True}, recorded_at=now())
write_json(data / "status.json", state)
write_json(data / "resume-checkpoint.json", state)
print(json.dumps(result, ensure_ascii=False))
