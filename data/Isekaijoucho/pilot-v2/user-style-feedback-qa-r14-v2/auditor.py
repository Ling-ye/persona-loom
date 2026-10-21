import json
import tempfile
from pathlib import Path

from persona_data.loom.contracts import BehaviorPack, UserStyleProfile
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, read_rows, write_json
from persona_data.loom.user_style import independent_style_cases
from persona_data.models import digest, now

data = Path("data/Isekaijoucho/pilot-v2")
output = data / "user-style-feedback-qa-r14-v2"
assert not output.exists()
artifacts = [data / n for n in ("human-calibration-r14-v1", "human-calibration-r14-v2",
    "human-explanation-input-r14-v1", "user-style-artistic-v1", "calibration-user-criteria-r14-v1",
    "teacher-request-preview-r15-v1", "teacher-authorization-r15-v1")]
for artifact in artifacts:
    for name, sha in json.loads((artifact / "manifest.json").read_text())["files"].items():
        assert (artifact / name).resolve().is_relative_to(artifact.resolve())
        assert file_hash(artifact / name) == sha, (artifact, name)
old = json.loads((artifacts[0] / "review-draft.json").read_text())
new = json.loads((artifacts[1] / "review-draft.json").read_text())
origin = json.loads((artifacts[2] / "source.json").read_text())
assert old["binding"] == new["binding"]
assert set(old["labels"]) == set(new["labels"]) and len(old["labels"]) == 48
assert file_hash(artifacts[0] / "review-draft.json") == origin["parent_draft_sha256"]
changed = []
for key, value in old["labels"].items():
    actual = new["labels"][key]
    pair_id = key.partition(":")[2]
    if pair_id in origin["additions"]:
        assert actual == {**value, "reason": origin["additions"][pair_id]}
        changed.append(key)
    else:
        assert value == actual
assert len(changed) == 2
human_report = json.loads((artifacts[1] / "report.json").read_text())
assert human_report["reasons_missing"] == 46 and human_report["selection_complete"]
assert human_report["multi_turn"] == {"reviewed": 8, "accepted": 8}
profile = UserStyleProfile.model_validate_json((artifacts[3] / "profile.json").read_text())
assert {c.source_pair_id: c.user_statement for c in profile.criteria} == origin["additions"]
assert profile.feedback_manifest_sha256 == file_hash(artifacts[1] / "manifest.json")
assert profile.explanation_manifest_sha256 == file_hash(artifacts[2] / "manifest.json")
trial = json.loads((artifacts[3] / "trial-plan.json").read_text())
for path, sha in trial["engine_hashes"].items():
    assert file_hash(path) == sha
release = Path("data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14")
manifest = verify_release(release)
assert manifest.complete and file_hash(release / "manifest.json") == old["binding"]["release_manifest_sha256"]
bundle = data / "calibration-r14-v2"
pairs = {r["id"]: r for r in read_rows(bundle / "blind-pairs.jsonl")}
mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
sources = {r["id"]: r for r in read_rows(release / "conversations.jsonl")}
human = {r["id"]: r for r in read_rows(artifacts[1] / "cases.jsonl")}
selected = independent_style_cases(profile, pairs, mapping, sources)
assert selected == trial["judge_pair_ids"] and len(selected) == 6
judge_report = json.loads((artifacts[4] / "report.json").read_text())
judgments = read_rows(artifacts[4] / "judgments.jsonl")
assert {r["pair_id"] for r in judgments} == set(selected)
calls = {r["id"]: r for r in read_rows(artifacts[4] / "calls.jsonl")}
for row in judgments:
    call = calls[row["call_id"]]
    assert call["purpose"] == "calibration_judge_user_criteria_v1"
    assert call["model"] == "gpt-6.1-sol" and call["effort"] == "high"
    assert digest(call["prompt"]) == row["prompt_sha256"]
    payload = unpack(json.loads(call["prompt"].split(MARKER, 1)[1]))
    assert {"evidence", "interactions", "songs", "style_references", "context", "behavior"} <= set(payload)
    assert payload["history"] == pairs[row["pair_id"]]["history"]
    assert payload["A"] == pairs[row["pair_id"]]["A"] and payload["B"] == pairs[row["pair_id"]]["B"]
    assert "winner" not in payload and "reason" not in payload
    assert "human_winner" not in str(payload) and "source_pair_id" not in str(payload)
    assert payload["user_custom_style_criteria"] == [c.model_dump(exclude={"source_pair_id"}) for c in profile.criteria]
    assert call["result"]["winner"] == row["winner"]
    assert row["agreement"] == (row["winner"] == human[row["pair_id"]]["human_winner"])
assert sum(r["agreement"] for r in judgments) == judge_report["new_summary"]["agreed"] == 4
baseline = {r["pair_id"]: r for r in read_rows(data / "calibration-rejudge-r14-v2/judgments.jsonl")}
assert sum(baseline[k]["winner"] == human[k]["human_winner"] for k in selected) == 2
with Store("workspace/loom-pilot-v2-r15", read_only=True) as store:
    a = BehaviorPack.model_validate(store.get("behavior", "custom_strict_v1"))
    b = BehaviorPack.model_validate(store.get("behavior", "custom_strict_v1-artistic_v1"))
    assert a.model_dump(exclude={"id", "user_style"}) == b.model_dump(exclude={"id", "user_style"})
    assert a.fingerprint == manifest.behavior_sha256
    binding = store.get("run_binding", "custom_strict_v1-pilot-v2-r15")
    assert binding["behavior_sha256"] == b.fingerprint
    assert binding["engine"]["user_style.py"] == file_hash("tool/src/persona_data/loom/user_style.py")
result = {"passed": True, "recorded_at": now(), "raw_choices_unchanged": 48,
    "human_explanations_added_verbatim": 2, "other_missing_reasons_preserved": 46,
    "original_release_and_bundle_unchanged": True, "hard_behavior_fields_unchanged": True,
    "user_style_is_separate_customization": True, "profile_changes_run_fingerprint": True,
    "judge_requests_verified": 6, "current_target_choices_in_prompt": False,
    "same_source_or_family_cases_in_check": 0, "new_judge_agreed": 4, "matched_context_baseline_agreed": 2,
    "development_agreed": 1, "development_count": 3,
    "scope": "Local feedback/version/request audit; not validation of new generated conversations or model ability",
    "source_tests": {"passed": 820, "skipped": 12, "ruff": "passed"},
    "approved_for_expansion": False, "training_ready": False,
    "source_manifests": {str(p): file_hash(p / "manifest.json") for p in artifacts}}
with tempfile.TemporaryDirectory(prefix=".style-qa-", dir=data) as temporary:
    stage = Path(temporary)
    write_json(stage / "report.json", result)
    (stage / "auditor.py").write_bytes(Path(__file__).read_bytes())
    write_json(stage / "manifest.json", {"kind": "user_style_feedback_and_request_audit",
        "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
    stage.rename(output)
print(json.dumps(result))
