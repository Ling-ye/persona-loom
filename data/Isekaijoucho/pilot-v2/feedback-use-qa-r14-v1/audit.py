import json
import tempfile
from pathlib import Path

from persona_data.loom.calibration_feedback import ASSETS
from persona_data.loom.contracts import DialogueRecord
from persona_data.loom.preference_judging import preference_examples
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, read_rows, write_json
from persona_data.loom.training import approved_calibration
from persona_data.models import digest, now

root = Path(__file__).resolve().parents[2]
data = root / "data/Isekaijoucho/pilot-v2"
release = root / "data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14"
bundle = data / "calibration-r14-v2"
feedback = data / "human-calibration-r14-v1"
state = json.loads((data / "status.json").read_text())
assert not state["worker_running"] and not state["worker_pids"]
assert not state["approved_for_expansion"] and not state["training_ready"]
verify_release(release)
assert file_hash(release / "manifest.json") == "a605b0e6dc564d610f87fd77b23526edf45352ef2bda743f14e0c523b47e5f04"
binding = json.loads((bundle / "binding.json").read_text())
for name, key in ASSETS.items():
    assert file_hash(bundle / name) == binding[key]
sources = {r["id"]: r for r in read_rows(release / "conversations.jsonl")}
pairs = {r["id"]: r for r in read_rows(bundle / "blind-pairs.jsonl")}
mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
human = {r["id"]: r for r in read_rows(feedback / "cases.jsonl")}
draft = json.loads((feedback / "review-draft.json").read_text())
assert draft["binding"] == binding and len(draft["labels"]) == 48
assert sum(row.get("accepted") is True for key, row in draft["labels"].items() if key.startswith("multi-turn:")) == 8
assert all(not row.get("reason", "").strip() for row in draft["labels"].values())
assert file_hash(feedback / "review-draft.json") == "4fc2e93a957517d2f4fa58c4c71b80dff67c3f8d5a73a554097c72a3056f4680"
old = [r for r in read_rows(data / "calibration-audit-r14-v2/calls.jsonl") if r["purpose"] == "calibration_judge"]
old_data = [unpack(json.loads(r["prompt"].split(MARKER, 1)[1])) for r in old]
assert len(old) == 40 and all(not {"songs", "interactions", "style_references"} & set(r) for r in old_data)

def verify_files(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        path = (folder / name).resolve()
        assert path.is_relative_to(folder.resolve()) and file_hash(path) == sha

def audit_judgments(folder, preference):
    verify_files(folder)
    rows = read_rows(folder / "judgments.jsonl")
    calls = {r["id"]: r for r in read_rows(folder / "calls.jsonl")}
    for row in rows:
        key = row["pair_id"]
        pair, call = pairs[key], calls[row["call_id"]]
        payload = unpack(json.loads(call["prompt"].split(MARKER, 1)[1]))
        assert call["model"] == "gpt-6.1-sol" and call["effort"] == "high"
        assert call["result"]["winner"] == row["winner"] and call["result"]["reason"] == row["reason"]
        assert call["prompt_sha256"] == row["prompt_sha256"] == digest(call["prompt"])
        assert {"songs", "interactions", "style_references", "context", "behavior"} <= set(payload)
        assert not {"winner", "human_winner", "teacher_winner", "human_reason"} & set(payload)
        assert all(payload[k] == pair[k] for k in ("history", "A", "B"))
        assert row["human_winner"] == draft["labels"]["blind-pairs:" + key]["winner"]
        assert row["inputs"]["judge_engine_sha256"] == file_hash(folder / "judge-engine.py")
        assert row["inputs"]["runner_engine_sha256"] == file_hash(folder / "runner-engine.py")
        if preference:
            target = DialogueRecord.model_validate(sources[mapping[key]["record_id"]])
            examples, receipts = preference_examples(target, pairs, mapping, human, sources)
            assert payload["preference_examples"] == examples
            assert digest(examples) == row["inputs"]["preference_examples_sha256"]
            assert receipts == row["inputs"]["example_receipts"]
            assert row["inputs"]["preference_engine_sha256"] == file_hash(folder / "preference-engine.py")
            assert all(r["split"] == "train" and not set(r["group_ids"]) & set(target.plan.group_ids)
                       and r["family"] != target.plan.family and r["record_id"] != target.id for r in receipts)
        else:
            assert "preference_examples" not in payload
    agreed = sum(row["winner"] == human[row["pair_id"]]["human_winner"] for row in rows)
    return {"pairs": len(rows), "agreed": agreed, "agreement": agreed / len(rows),
            "unique_call_ids": len(calls), "sources_verified": True, "target_label_leaks": 0}

verify_files(feedback)
context = audit_judgments(data / "calibration-rejudge-r14-v2", False)
screen = audit_judgments(data / "calibration-preference-screen-r14-v1", True)
preferred_root = data / "calibration-rejudge-r14-preferences-v1"
preferred = audit_judgments(preferred_root, True) if preferred_root.exists() else None
with Store(root / "workspace/loom-pilot-v2-r14", read_only=True) as store:
    for source in sources.values():
        accepted = store.get("accepted", source["plan"]["id"])
        assert accepted["messages"] == source["messages"]
        assert accepted["supervised_assistant_indices"] == source["supervised_assistant_indices"]
    assert not approved_calibration(store)
report = {"recorded_at": now(), "human_choices": 40, "multi_turn_passed": 8,
    "missing_human_reasons": 48, "original_dataset_unchanged": True, "original_calibration_unchanged": True,
    "accepted_messages_and_supervision_unchanged": True, "old_comparisons_missing_sources": 40,
    "context_v2": context, "preference_screen": screen, "full_preference_trial": preferred,
    "validation_or_same_group_examples": 0, "approved_for_expansion": False, "training_started": False,
    "tests": {"passed": 809, "skipped": 12}, "scope": "Development calibration, not trained-model evaluation",
    "audit_script_sha256": file_hash(__file__)}
output = data / "feedback-use-qa-r14-v1"
assert not output.exists()
with tempfile.TemporaryDirectory(prefix=".feedback-use-qa-", dir=data) as temporary:
    stage = Path(temporary)
    write_json(stage / "report.json", report)
    (stage / "audit.py").write_bytes(Path(__file__).read_bytes())
    write_json(stage / "manifest.json", {"files": {p.name: file_hash(p) for p in stage.iterdir()}})
    stage.rename(output)
print(json.dumps(report, ensure_ascii=False, indent=2))
