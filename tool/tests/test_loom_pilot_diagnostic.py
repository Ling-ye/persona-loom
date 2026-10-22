"""Pilot-only admission does not forge calibration or consume the frozen suite."""
from copy import deepcopy

import pytest
import yaml
from test_loom_pipeline import pack, record, setup
from test_loom_user_style import profile

from persona_data.loom.contracts import DatasetRelease, PilotPolicy, Recipe
from persona_data.loom.diagnostic_evaluation import checkpoint_rank
from persona_data.loom.pilot_development import case_shell, memory_cases
from persona_data.loom.pilot_diagnostic import (
    LENGTHS,
    QUOTAS,
    artifact_stage,
    diagnostic_admission,
    pilot_inputs,
    verify_bundle,
    write_pilot_experiments,
)
from persona_data.loom.release import factory_rows
from persona_data.loom.store import Store, file_hash, write_json, write_rows
from persona_data.models import digest, now


def seal(root, **meta):
    write_json(root / "manifest.json", {**meta, "files": {p.name: file_hash(p) for p in root.iterdir()
                                                          if p.name != "manifest.json"}})


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root, feedback, suite = [tmp_path / name for name in ("release", "feedback", "suite")]
    for path in (root, feedback, suite):
        path.mkdir()
    report = {"selection_complete": True, "summary": {"pairs": 40}, "multi_turn": {"reviewed": 8, "accepted": 8},
              "binding": {"release_manifest_sha256": "old-human-reviewed-release"}}
    write_json(feedback / "report.json", report)
    write_rows(feedback / "cases.jsonl", [{"id": "0", "human_reason": "具体作品", "split": "train"}])
    seal(feedback, release_manifest_sha256=report["binding"]["release_manifest_sha256"])
    behavior = pack().model_copy(update={"id": "TEST artistic", "user_style": profile(
        feedback_manifest_sha256=file_hash(feedback / "manifest.json"))})
    recipe = Recipe(id="TEST", behavior_id=behavior.id, targets={"train": 100, "validation": 20},
                    pilot=PilotPolicy(reserved_suite="TEST reserved suite"))
    records, audits = [], []
    with Store(tmp_path / "store") as store:
        persona = setup(store)
        store.put("behavior", behavior.id, behavior)
        for split, category_counts in QUOTAS.items():
            turns = [n for bucket, count in LENGTHS[split].items()
                     for n in [1 if bucket == "1" else 3 if bucket == "2-6" else 8] * count]
            categories = [c for c, count in category_counts.items() for _ in range(count)]
            for i, (n, category) in enumerate(zip(turns, categories, strict=True)):
                r = record(n)
                r.id = f"TEST:{split}:{i}"
                r.plan = r.plan.model_copy(update={"id": r.id, "family": r.id, "split": split,
                    "category": category, "group_ids": ["source:" + split], "run_fingerprint": "TEST binding",
                    "behavior_id": behavior.id, "behavior_sha256": behavior.fingerprint})
                r.persona_sha256 = digest(persona.model_dump(mode="json"))
                r.lineage[0].parent_ids = ["e1:" + split]
                for m in r.messages:
                    if m.role == "user":
                        m.content += " " + r.id
                records.append(r)
                audits.append({"record_id": r.id,
                    "record_sha256": digest(r.model_copy(update={"reviews": []}).model_dump(mode="json")),
                    "turns": [{"assistant_index": j, **{k: True for k in (
                        "factual_support", "reaction_fit", "body_style", "continuity", "customization",
                        "chinese_naturalness", "responsive", "memory_consistency")}} for j in range(n)]})
        binding = {"id": "TEST binding"}
        store.put("run_binding", recipe.id, binding)
        write_json(root / "run-binding.json", binding)
        for name in ("conversations.jsonl", "dialogues.jsonl"):
            write_rows(root / name, records)
        write_rows(root / "turn-reviews.jsonl", audits)
        write_rows(root / "records.jsonl", [row for r in records for row in factory_rows(r)])
        write_json(root / "factory-labels.json", {"labels_verified": True, "no_truncation": True,
            "template": "qwen3_5", "enable_thinking": False,
            "records": [{"id": r.id, "tokens": 400, "supervised_tokens": 200, "supervision": "all_assistant"}
                        for r in records]})
        write_json(root / "behavior.json", behavior)
        write_json(root / "recipe.json", recipe)
        release = DatasetRelease(id="TEST", behavior_id=behavior.id, behavior_sha256=behavior.fingerprint,
            persona_sha256=digest(persona.model_dump(mode="json")), recipe_sha256=digest(recipe.model_dump()),
            files={p.name: file_hash(p) for p in root.iterdir()}, counts=recipe.targets, targets=recipe.targets,
            complete=True, audit_status="awaiting_human_calibration", statistics={"conversation_tokens": {}}, created_at=now())
        write_json(root / "manifest.json", release)
        cases = []
        for r in records:
            if r.plan.split == "validation":
                category = {"alignment": "speech", "general": "reaction"}.get(r.plan.category, r.plan.category)
                case = case_shell(r.id, category, [f"TEST USER {r.id} {i}" for i in range(r.plan.turns)],
                                  r.plan.context, behavior)
                case.update(checks=["TEST CHECK"] * r.plan.turns, source_plan_id=r.plan.id,
                            source_category=r.plan.category, reference_replies_used=False)
                cases.append(case)
        cases.extend(memory_cases(behavior))
        write_rows(suite / "cases.jsonl", cases)
        seal(suite, kind="pilot_development", purpose="development", cases=24,
             behavior_sha256=behavior.fingerprint, release_manifest_sha256=file_hash(root / "manifest.json"))
        # The full source eligibility checks have their own real pilot tests.
        monkeypatch.setattr("persona_data.loom.pilot_release.validate_pilot_release", lambda *args: {})
        yield store, root, suite, feedback


def test_diagnostic_admission_preserves_missing_reasons_and_separate_human_scope(inputs, tmp_path):
    store, release, suite, feedback = inputs
    result = diagnostic_admission(store, release, suite, feedback)
    assert result["diagnostic_training_allowed"] and result["human_selection_complete"]
    assert not result["approved_for_expansion"] and not result["machine_judge_calibrated"]
    assert not result["new_release_human_review_complete"]
    output = tmp_path / "experiments"
    write_pilot_experiments(store, release, tmp_path / "factory", tmp_path / "model", suite, output, feedback)
    for name in ("lr5e-5", "lr1e-4"):
        cfg = yaml.safe_load((output / (name + ".native.yaml")).read_text())
        assert "adapter_name_or_path" not in cfg and not cfg["mask_history"] and not cfg["train_on_prompt"]
        assert cfg["quantization_bit"] == 4 and cfg["num_train_epochs"] == 2
    assert yaml.safe_load((output / "evaluation-short.yaml").read_text())["expected_cases"] == 24
    assert not store.objects("calibration") and not store.objects("human_review")


@pytest.mark.parametrize("damage", ["partial", "quota", "run", "review", "mask", "length"])
def test_resealed_partial_or_invalid_pilot_is_still_rejected(inputs, damage):
    _, release, _, _ = inputs
    import json
    manifest = json.loads((release / "manifest.json").read_text())
    if damage == "partial":
        manifest["complete"] = False
    else:
        filename = "factory-labels.json" if damage == "length" else "conversations.jsonl"
        if damage == "length":
            data = json.loads((release / filename).read_text())
            data["records"][0]["tokens"] = 4097
            write_json(release / filename, data)
        else:
            from persona_data.loom.store import read_rows
            rows = read_rows(release / filename)
            if damage == "quota":
                rows.pop()
            elif damage == "run":
                rows[0]["plan"]["run_fingerprint"] = "OTHER"
            elif damage == "review":
                rows[0]["reviews"] = []
            else:
                rows[-1]["supervised_assistant_indices"] = [7]
            write_rows(release / filename, rows)
        manifest["files"][filename] = file_hash(release / filename)
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError):
        pilot_inputs(release)


def test_heldout_suite_and_wrong_feedback_do_not_grant_diagnostic_admission(inputs):
    store, release, suite, feedback = inputs
    seal(suite, kind="frozen_evaluation", purpose="heldout", cases=24,
         release_manifest_sha256=file_hash(release / "manifest.json"))
    with pytest.raises(ValueError, match="development suite"):
        diagnostic_admission(store, release, suite, feedback)
    (feedback / "cases.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        diagnostic_admission(store, release, suite, feedback)


def test_memory_probes_have_causal_boundaries_and_do_not_reuse_reference_answers():
    cases = memory_cases(pack())
    assert len(cases) == 4
    for case in cases:
        assert len(case["users"]) == 12 and [s["start_turn"] for s in case["sessions"]] == [0, 4, 8]
        assert all(0 <= t < s["start_turn"] for s in case["sessions"] for t in s["memory_from_turns"])
        assert "answers" not in case


def test_selection_prioritizes_critical_errors_and_never_uses_persona_score():
    candidate = {"metrics": {"critical_turns": 0, "joint_rule_and_responsive_rate": .8, "repetition_rate": .1},
                 "validation_loss": 2.0, "learning_rate": 5e-5, "epoch": 1}
    bad = deepcopy(candidate)
    bad["metrics"].update(critical_turns=1, joint_rule_and_responsive_rate=1.0)
    bad["validation_loss"] = .1
    assert checkpoint_rank(candidate) < checkpoint_rank(bad)
    bad["validation_loss"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        checkpoint_rank(bad)


def test_interrupted_bundle_is_not_published_and_extra_files_are_rejected(tmp_path):
    output = tmp_path / "artifact"
    with pytest.raises(RuntimeError):
        with artifact_stage(output) as stage:
            (stage / "partial").write_text("TEST")
            raise RuntimeError("interrupted")
    assert not output.exists()
    with artifact_stage(output) as stage:
        (stage / "complete").write_text("TEST")
        seal(stage, kind="TEST")
    verify_bundle(output)
    (output / "extra").write_text("TEST")
    with pytest.raises(ValueError, match="file set"):
        verify_bundle(output)


def test_development_scripts_receive_plans_and_exposed_facts_without_reference_replies(inputs, tmp_path, monkeypatch):
    from persona_data.loom.contracts import Claim
    from persona_data.loom.pilot_development import DevelopmentScript, build_development
    from persona_data.loom.store import read_rows

    store, release, _, _ = inputs
    captured = pilot_inputs(release)
    logical = captured[3]
    for r in logical:
        if r.plan.split == "train":
            r.annotations[0].public_claims = [Claim(text="TEST SUPERVISED FACT", evidence_ids=["fact-a", "fact-b"])]
        else:
            r.plan.evidence_ids = ["fact-unseen"]
            r.plan.context.supplemental_facts = ["TEST ORIGINAL PROVIDED ANSWER"]
        for m in r.messages:
            if m.role == "assistant":
                m.content = "TEST REFERENCE REPLY MUST NOT ENTER SCRIPT PROMPT"
    monkeypatch.setattr("persona_data.loom.pilot_development.pilot_inputs", lambda path: captured)
    write_rows(release / "evidence.jsonl", [{"id": ref, "quote": "TEST PUBLIC FACT", "uses": ["fact"]}
                                          for ref in ("fact-a", "fact-b", "fact-unseen")])
    write_json(release / "run-binding.json", {"evaluation_reservation": {"evidence_ids": []}})
    regression = tmp_path / "regression.jsonl"
    write_rows(regression, [{"id": str(i)} for i in range(12)])

    class Teacher:
        identity = {"model": "TEST", "effort": "high"}
        calls = []

        def call(self, purpose, instruction, data, schema):
            import json
            assert "TEST REFERENCE REPLY" not in json.dumps(data)
            source = data if purpose == "pilot_development_script" else data["source"]
            assert "messages" not in source["plan"] and "annotations" not in source["plan"]
            if source["knowledge_mode"] == "known_fact_new_context":
                assert source["exposed_training_claims"] == ["TEST SUPERVISED FACT"]
                assert source["plan"]["context"]["supplemental_facts"] == []
            self.calls.append(purpose)
            if schema is DevelopmentScript:
                n = data["plan"]["turns"]
                value = schema(users=[f"TEST INDEPENDENT USER {data['plan']['id']} {i}" for i in range(n)],
                               checks=["TEST CHECK"] * n)
            else:
                value = schema(accepted=True, no_assumed_model_answers=True, faithful_goal_and_facts=True, reasons=["TEST"])
            call_id = digest([purpose, data])
            self.store.put("teacher_call", call_id, {"result": value.model_dump()})
            return value, call_id, "TEST"

    teacher = Teacher()
    output = tmp_path / "development"
    result = build_development(store, teacher, release, output, regression)
    assert result["cases"] == 24 and len(teacher.calls) == 40
    assert build_development(store, teacher, release, output, regression) == result
    assert len(teacher.calls) == 40
    cases = read_rows(output / "cases.jsonl")
    assert all(c["sessions"][0]["context"]["supplemental_facts"] == [] for c in cases
               if c["knowledge_status"] == "known_fact_new_context")
    from persona_data.loom.pilot_diagnostic import validate_development_cases
    validate_development_cases(cases, logical, captured[2])
