import json
import tempfile
from pathlib import Path

from persona_data.loom.contracts import BehaviorPack, DialogueRecord
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.release import verify_release
from persona_data.loom.store import file_hash, read_rows, write_json
from persona_data.models import digest, now

data = Path("data/Isekaijoucho/pilot-v2")
probe = data / "user-style-probe-r15-v1"
output = data / "user-style-probe-qa-r15-v1"
assert probe.exists() and not output.exists()
manifest = json.loads((probe / "manifest.json").read_text())
assert set(manifest["files"]) == {p.name for p in probe.iterdir()} - {"manifest.json"}
for name, sha in manifest["files"].items():
    assert (probe / name).resolve().is_relative_to(probe.resolve())
    assert file_hash(probe / name) == sha
trial = json.loads((probe / "trial-plan.json").read_text())
for name, sha in trial["engine_hashes"].items():
    assert file_hash(probe / ("engine-" + Path(name).name)) == sha
old_release = Path("data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14")
old_manifest = verify_release(old_release)
assert old_manifest.complete and file_hash(old_release / "manifest.json") == trial["release_manifest_sha256"]
report = json.loads((probe / "report.json").read_text())
summary = json.loads((probe / "style-summary.json").read_text())
pack = BehaviorPack.model_validate_json((probe / "behavior-pack.json").read_text())
binding = json.loads((probe / "binding.json").read_text())
assert binding["behavior_sha256"] == pack.fingerprint and pack.user_style
calls = {r["id"]: r for r in read_rows(probe / "calls.jsonl")}
supplement = data / "user-style-probe-receipts-r15-v1"
supplement_report = json.loads((supplement / "report.json").read_text())
assert supplement_report["parent_probe_manifest_sha256"] == file_hash(probe / "manifest.json")
for name, sha in json.loads((supplement / "manifest.json").read_text())["files"].items():
    assert file_hash(supplement / name) == sha
for call in read_rows(supplement / "calls.jsonl"):
    assert call["id"] not in calls or call == calls[call["id"]]
    calls[call["id"]] = call
checkpoints = {r["id"]: r for r in read_rows(probe / "dialogue_checkpoint.jsonl")}
reviews = {r["record_id"]: r for r in read_rows(probe / "turn-reviews.jsonl")}
records = [DialogueRecord.model_validate(r) for r in read_rows(probe / "conversations.jsonl")]
assert len(records) == report["logical_dialogues"] == summary["accepted"]
slots = {s["id"] for s in trial["generation_probe_slots"]}
assert {r.plan.id for r in records} <= slots and len({r.plan.id for r in records}) == len(records)
verified_actors, verified_users, style_assessments = 0, 0, 0
for record in records:
    assert record.plan.run_fingerprint == binding["id"]
    assert record.plan.behavior_id == pack.id and record.plan.behavior_sha256 == pack.fingerprint
    assert record.supervised_assistant_indices == list(range(record.plan.turns))
    assert record.reviews[-1].accepted and record.reviews[-1].same_source_judge
    checkpoint = checkpoints[record.id + ":prefix:" + str(record.plan.turns)]
    assert checkpoint["messages"] == [m.model_dump() for m in record.messages]
    assert checkpoint["annotations"] == [a.model_dump(mode="json") for a in record.annotations]
    for i, refs in enumerate(checkpoint["turn_calls"]):
        actor = calls[refs["assistant"]]
        assert actor["purpose"] == "character_turn" and actor["model"] == "gpt-6.1-sol" and actor["effort"] == "high"
        payload = unpack(json.loads(actor["prompt"].split(MARKER, 1)[1]))
        assert payload["behavior"] == pack.model_dump(mode="json")
        assert payload["messages"] == [m.model_dump() for m in record.messages[:2 * i + 2]]
        assert actor["result"]["content"] == record.messages[2 * i + 2].content
        assert digest(actor["prompt"]) == actor["prompt_sha256"]
        verified_actors += 1
        if i:
            user = calls[refs["user"]]
            assert user["purpose"] == "user_turn"
            payload = unpack(json.loads(user["prompt"].split(MARKER, 1)[1]))
            assert payload["history"] == [m.model_dump() for m in record.messages[1:2 * i + 1]]
            assert user["result"]["content"] == record.messages[2 * i + 1].content
            verified_users += 1
    audit = reviews[record.id]
    assert audit["record_sha256"] == digest(record.model_copy(update={"reviews": record.reviews[:-1]}).model_dump(mode="json"))
    assert len(audit["turns"]) == record.plan.turns
    for i, turn in enumerate(audit["turns"]):
        assert turn["assistant_index"] == i and "user_custom_style" in turn
        assert all(turn[k] for k in ("factual_support", "reaction_fit", "body_style", "continuity",
            "customization", "chinese_naturalness", "responsive", "memory_consistency"))
        assert all(0 < j <= 2 * i + 1 for j in turn["history_used"])
        if i:
            assert any(j < 2 * i + 1 for j in turn["history_used"])
        style_assessments += 1
    # The review receives complete sources, but no actor self-assessment.
    reviewer = calls[audit["call_id"]]
    payload = unpack(json.loads(reviewer["prompt"].split(MARKER, 1)[1]))
    assert payload["messages"] == [m.model_dump() for m in record.messages]
    assert "annotations" not in payload and "previous_expression_actions" not in payload
    assert payload["behavior"]["user_style"] == pack.user_style.model_dump(mode="json")
if records:
    labels = json.loads((probe / "factory-labels.json").read_text())
    assert labels["labels_verified"] and labels["no_truncation"] and labels["enable_thinking"] is False
    assert all(r["tokens"] <= 4096 and r["supervised_tokens"] > 0 for r in labels["records"])
assert verified_actors == style_assessments == summary["assistant_turns"]
assert verified_users == verified_actors - len(records)
assert not summary["is_complete_120_release"] and not summary["training_ready"]
result = {"structural_audit_passed": True, "recorded_at": now(),
    "probe_complete": report["checkpoint_complete"], "accepted_logical_dialogues": len(records), "target": 12,
    "actual_actor_history_and_output_verified": verified_actors,
    "actual_simulated_user_history_and_output_verified": verified_users,
    "per_turn_separate_user_style_assessments": style_assessments,
    "normal_sft_targets_include_all_assistant_turns": True,
    "factory_labels_verified": report["factory_labels_verified"],
    "raw_call_prompt_hashes_and_model_verified": True, "future_messages_in_generation_prompt": False,
    "actor_quality_annotations_given_to_reviewer": False, "baseline_120_release_unchanged": True,
    "probe_manifest_sha256": file_hash(probe / "manifest.json"),
    "key_associated_receipts_manifest_sha256": file_hash(supplement / "manifest.json"),
    "training_ready": False, "formal_expansion_approved": False,
    "scope": "Version/source/causal-history/label audit; same-source style opinions do not prove persona similarity"}
with tempfile.TemporaryDirectory(prefix=".probe-qa-", dir=data) as temporary:
    stage = Path(temporary)
    write_json(stage / "report.json", result)
    (stage / "auditor.py").write_bytes(Path(__file__).read_bytes())
    write_json(stage / "manifest.json", {"kind": "user_style_probe_delivery_audit",
        "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
    stage.rename(output)
print(json.dumps(result))
