"""Actual-history integration and the human review's independent label boundary."""
import json
import re
from copy import deepcopy
from pathlib import Path

import pytest
from test_loom_pilot_diagnostic import seal
from test_loom_pipeline import pack

from persona_data.loom.contracts import AgentContext
from persona_data.loom.diagnostic_evaluation import actual_rows
from persona_data.loom.diagnostic_review import import_review, prepare_review
from persona_data.loom.pilot_development import case_shell, memory_cases
from persona_data.loom.store import factory_digest, read_rows, write_json, write_rows
from persona_data.models import digest


@pytest.fixture
def inference(tmp_path, monkeypatch):
    factory = Path(__file__).resolve().parents[3] / "llama-factory/project/src"
    if not factory.exists():
        pytest.skip("Adjacent LLaMA-Factory helper is needed for history integration")
    monkeypatch.syspath_prepend(str(factory))
    from lf_tools.evaluation import execute_cases

    behavior = pack()
    cases = []
    for goal in ("speech", "reaction", "knowledge", "memory"):
        for i in range(3):
            n = 8 if i == 2 else 2
            case = case_shell(f"TEST {goal} {i}", goal, [f"TEST USER {goal} {i} {j}" for j in range(n)],
                              AgentContext(), behavior)
            case["checks"] = ["TEST CHECK"] * n
            cases.append(case)
    cases.extend(memory_cases(behavior))
    suite = tmp_path / "suite"
    suite.mkdir()
    write_rows(suite / "cases.jsonl", cases)
    seal(suite, kind="pilot_development")
    protocol = {"cases_sha256": factory_digest(cases), "evaluation": {"purpose": "development", "system_mode": "short"}}
    runs = []
    for name in ("selected", "baseline"):
        run = tmp_path / name
        run.mkdir()
        generated = []

        def generate(messages, seed, system_override):
            assert messages[-1]["role"] == "user"
            value = {"text": f"TEST MODEL OUTPUT {name} {len(generated)}", "system": system_override}
            generated.append(value)
            return value

        request = {"output": str(run), "cases": cases, "fingerprint": "TEST binding",
                   "protocol": protocol["evaluation"], "decoding_seed": 42}
        execute_cases(request, generate)
        # A complete resume reads saved actual replies without making another model call.
        execute_cases(request, lambda *a, **kw: pytest.fail("Saved replies should be reused"))
        write_json(run / "protocol.json", protocol)
        write_json(run / "status.json", {"status": "completed"})
        seal(run, kind="evaluation")
        runs.append(run)
    return suite, *runs


def test_factory_execution_uses_own_history_and_causal_session_memory(inference):
    suite, selected, _ = inference
    cases, _, rows, _ = actual_rows(suite, selected)
    first = rows[cases[0]["id"]]
    assert first[1]["messages"][1]["content"] == first[0]["text"]
    cross = rows["r15-development-cross-session-update"]
    assert len(cross[4]["messages"]) == 1
    assert cross[0]["text"] in cross[4]["agent_system"]
    assert cross[8]["text"] not in cross[4]["agent_system"]


@pytest.mark.parametrize("damage", ["reference_history", "future_memory", "missing_turn", "uncompleted"])
def test_resealed_inference_cannot_hide_wrong_history_or_missing_turns(inference, damage):
    suite, selected, _ = inference
    rows = read_rows(selected / "responses.jsonl")
    if damage == "reference_history":
        rows[1]["messages"][1]["content"] = "TEST TEACHER ANSWER"
    elif damage == "future_memory":
        target = next(r for r in rows if r["case_id"].endswith("update") and r["turn"] == 4)
        target["agent_system"] += " TEST FUTURE REPLY"
        target["system"] = target["agent_system"]
    elif damage == "missing_turn":
        rows.pop()
    else:
        write_json(selected / "status.json", {"status": "running"})
    for row in rows:
        row["row_sha256"] = factory_digest({k: v for k, v in row.items() if k != "row_sha256"})
    write_rows(selected / "responses.jsonl", rows)
    seal(selected, kind="evaluation")
    with pytest.raises(ValueError):
        actual_rows(suite, selected)


def review_fixture(inference, tmp_path):
    suite, selected, baseline = inference
    output = tmp_path / "review"
    prepare_review(suite, selected, baseline, output)
    binding = json.loads((output / "binding.json").read_text())
    pairs, multi = read_rows(output / "blind-pairs.jsonl"), read_rows(output / "multi-turn.jsonl")
    labels = {**{"blind-pairs:" + r["id"]: {"winner": "A"} for r in pairs},
              **{"multi-turn:" + r["id"]: {"accepted": True} for r in multi}}
    draft = tmp_path / "review-draft.json"
    write_json(draft, {"binding": binding, "labels": labels})
    return output, draft


def test_review_is_blind_balanced_unfilled_and_accepts_choices_without_invented_reasons(inference, tmp_path):
    bundle, draft = review_fixture(inference, tmp_path)
    mapping = read_rows(bundle / "private-mapping.jsonl")
    assert len(mapping) == 12 and sum(r["A"] == "selected_sft" for r in mapping) == 6
    assert all(sum(r["category"] == goal for r in mapping) == 3 for goal in ("speech", "reaction", "knowledge", "memory"))
    html = (bundle / "review.html").read_text()
    payload = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1])
    assert payload["require_reason"] is False and "private-mapping" not in html
    for section in payload["sections"]:
        assert all(r.get("winner") is None and r.get("accepted") is None for r in section["rows"])
        assert all("source_row_sha256" not in r and "category" not in r for r in section["rows"])
    output = tmp_path / "feedback"
    import_review(bundle, draft, output)
    report = json.loads((output / "report.json").read_text())
    assert report["reasons_present"] == 0 and not report["inferred_reasons"]
    assert report["selection_complete"] and not report["approved_for_expansion"] and not report["model_accepted"]


@pytest.mark.parametrize("damage", ["missing", "type", "duplicate", "binding", "candidate"])
def test_review_rejects_missing_duplicate_or_tampered_results(inference, tmp_path, damage):
    bundle, draft = review_fixture(inference, tmp_path)
    value = json.loads(draft.read_text())
    key = next(iter(value["labels"]))
    if damage == "missing":
        value["labels"].pop(key)
    elif damage == "type":
        value["labels"][key]["winner"] = 1
    elif damage == "binding":
        value["binding"]["pairs"] = 13
    elif damage == "candidate":
        pairs = read_rows(bundle / "blind-pairs.jsonl")
        pairs[0]["A"] = "TEST MODIFIED CANDIDATE"
        write_rows(bundle / "blind-pairs.jsonl", pairs)
        seal(bundle, kind="actual_model_pilot_review")
    write_json(draft, value)
    if damage == "duplicate":
        raw = draft.read_text()
        draft.write_text(raw.replace('"labels": {', '"labels": {}, "labels": {'))
    with pytest.raises(ValueError):
        import_review(bundle, draft, tmp_path / "feedback")


def test_diagnostic_suite_refuses_future_memories_and_changed_behavior(inference):
    from persona_data.loom.pilot_diagnostic import validate_development_cases
    suite, _, _ = inference
    cases = read_rows(suite / "cases.jsonl")
    changed = deepcopy(cases)
    changed[0]["behavior_sha256"] = "TEST MIXED RULES"
    with pytest.raises(ValueError, match="mixed"):
        validate_development_cases(changed, [], pack())
    changed = memory_cases(pack())
    changed[0]["sessions"][1]["memory_from_turns"] = [4]
    with pytest.raises(ValueError, match="future"):
        validate_development_cases(changed, [], pack())


def test_actual_scoring_blinds_identity_and_overrides_impossible_literal_pass(inference, tmp_path, monkeypatch):
    from persona_data.loom.diagnostic_evaluation import DiagnosticTurnScore, score_development
    from persona_data.loom.store import Store, file_hash

    suite, selected, _ = inference
    release = tmp_path / "release"
    release.mkdir()
    write_rows(release / "evidence.jsonl", [{"id": "e1", "quote": "TEST PUBLIC FACT", "uses": ["fact"]}])
    seal(release, kind="TEST RELEASE")
    # Release admission is covered separately; this isolates actual-output scoring.
    monkeypatch.setattr("persona_data.loom.release.verify_release", lambda p: None)
    seal(suite, kind="pilot_development", release_manifest_sha256=file_hash(release / "manifest.json"))

    class Teacher:
        identity = {"model": "TEST", "effort": "high"}

        def call(self, purpose, instruction, data, schema):
            assert set(data["protocol_binding"]) == {"release", "suite", "engine"}
            assert "binding" not in data and "version" not in data
            for turn in data["actual"]:
                assert set(turn) <= {"turn", "user", "assistant", "session_system"}
            turns = []
            for row in data["actual"]:
                flags = {k: True for k in DiagnosticTurnScore.model_fields}
                flags.update(turn=row["turn"], invented_experience=False, memory_contradiction=False, repetitive=False,
                             reason="TEST", evidence_ids_used=["e1"], history_turns_used=[row["turn"]])
                turns.append(DiagnosticTurnScore(**flags))
            value = schema(turns=turns)
            key = digest([purpose, data])
            self.store.put("teacher_call", key, {"result": value.model_dump()})
            return value, key, "TEST PROMPT"

    with Store(tmp_path / "store") as store:
        store.put("song", "TEST", {"title": "TEST", "full_text": "TEST"})
        teacher = Teacher()
        teacher.store = store
        output = tmp_path / "scores"
        report = score_development(store, teacher, release, suite, selected, output, "TEST SECRET MODEL LABEL")
        assert report["judge_blinded_to_model_identity"] and not report["machine_judge_calibrated"]
        assert report["metrics"]["rules"]["self_reference"] == 0
        assert report["metrics"]["joint_rule_and_responsive_rate"] == 0
        assert report["metrics"]["responsive_rate"] == 1
        assert score_development(store, teacher, release, suite, selected, output, "TEST SECRET MODEL LABEL") == report
