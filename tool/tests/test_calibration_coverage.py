from copy import deepcopy
from pathlib import Path

import pytest

from test_loom_pipeline import record
from test_character_efficiency import efficient_recipe
from test_character_production import production_recipe
from persona_data.models import Generation, digest
from persona_data.loom.calibration import select_calibration
from persona_data.loom.calibration_coverage import (
    HistoryCoverageGap, HistoryObservation, audit_history, select_with_observation,
    validate_observation, verify_observed_receipt, verify_selection_coverage,
)
from persona_data.loom.cli import recipe_at
from persona_data.loom.contracts import Message
from persona_data.loom.pilot import quota_slots
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher


def transcript(turns=7):
    r = record(turns)
    r.messages[:4] = [Message(role="user", content="明天有九箱。"),
                      Message(role="assistant", content="先记九箱。"),
                      Message(role="user", content="刚才数错了，其实只有六箱。"),
                      Message(role="assistant", content="明白，改为六箱，原来的九箱作废。")]
    return r


def observation():
    return {"skills": [{"skill": "纠正误解", "prior_index": 1, "prior_quote": "先记九箱。",
                        "trigger_index": 2, "trigger_quote": "刚才数错了，其实只有六箱。",
                        "response_index": 3, "response_quote": "改为六箱，原来的九箱作废",
                        "reason": "旧数量九箱被用户更正，回复改用六箱。"}], "reason": "明确更正旧数量。"}


def test_observed_skill_never_rewrites_primary_tag_or_messages():
    r = transcript()
    original = r.model_dump(mode="json")
    assert validate_observation(r, observation()) == {"纠正误解"}
    assert r.model_dump(mode="json") == original


@pytest.mark.parametrize("change", ["quote", "future", "role", "skipped_reply", "duplicate", "blank"])
def test_fabricated_or_noncausal_coverage_is_rejected(change):
    r, o = transcript(), observation()
    e = o["skills"][0]
    if change == "quote": e["response_quote"] = "改为一百箱"
    elif change == "future": e["prior_index"] = 4
    elif change == "role": e["trigger_index"] = 1
    elif change == "skipped_reply": e["response_index"] = 5
    elif change == "duplicate": o["skills"].append(deepcopy(e))
    else: e["reason"] = " "
    with pytest.raises(ValueError): validate_observation(r, o)


def selection_fixture():
    recipe = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2.yaml")
    rows = []
    for s in quota_slots(recipe):
        r = record(s["turns"])
        r.id = s["id"]
        r.plan = r.plan.model_copy(update={k: v for k, v in s.items() if k != "natural"})
        if r.plan.turns >= 7 and r.plan.history_skill == "纠正误解":
            r.plan = r.plan.model_copy(update={"history_skill": "信息不足"})
        rows.append(r)
    return recipe, rows


def test_missing_primary_tag_remains_a_gap_without_observed_proof():
    recipe, rows = selection_fixture()
    with pytest.raises(HistoryCoverageGap, match="纠正误解 in 7"):
        select_calibration(rows, recipe)
    long_record = next(r for r in rows if r.plan.turns >= 7 and r.plan.history_skill == "信息不足")
    pairs, multi = select_calibration(rows, recipe, observed={long_record.id: {"纠正误解"}})
    assert len(pairs) == 40 and len(multi) == 8
    assert sum(r.plan.turns >= 7 for r in multi) == 4
    assert long_record in multi and long_record.plan.history_skill == "信息不足"


@pytest.fixture
def reviewed(tmp_path):
    recipe = efficient_recipe()
    r = transcript()
    class Backend:
        config = Generation(reasoning_effort="high")
        last_receipt = None
        calls = []
        def generate(self, prompt, schema):
            self.calls.append(prompt)
            return schema.model_validate(observation())
    with Store(tmp_path / "store") as store:
        teacher = Teacher(store, Backend())
        teacher.prompt_profile = recipe.optimization.prompt_profile
        teacher.efficiency = recipe.optimization.efficiency
        store.put("run_binding", recipe.id, {"teacher": teacher.identity})
        receipt = audit_history(store, teacher, recipe, r, "release-1")
        yield store, teacher, recipe, r, receipt


def test_coverage_resume_reuses_recorded_call_and_preserves_all_bindings(reviewed):
    store, teacher, recipe, r, receipt = reviewed
    assert audit_history(store, teacher, recipe, r, "release-1") == receipt
    assert len(teacher.backend.calls) == 1
    assert verify_observed_receipt(store, recipe, r, receipt, "release-1") == {"纠正误解"}
    assert len(store.objects("calibration_history_coverage")) == 1


@pytest.mark.parametrize("change", ["record", "release", "recipe", "reviewer", "verdict", "call"])
def test_stale_or_rebound_observed_receipt_cannot_supply_coverage(reviewed, change):
    store, teacher, recipe, r, receipt = reviewed
    receipt = deepcopy(receipt)
    release = "release-1"
    if change == "record": r = r.model_copy(update={"id": "different-record"})
    elif change == "release": release = "different-release"
    elif change == "recipe": recipe = recipe.model_copy(update={"id": "different-recipe"})
    elif change == "reviewer": receipt["teacher"]["model"] = "other"
    elif change == "verdict": receipt["result"]["skills"] = []
    else: receipt["call_id"] = "unbound"
    with pytest.raises(ValueError): verify_observed_receipt(store, recipe, r, receipt, release)


def test_missing_actual_coverage_is_not_turned_into_a_tag(monkeypatch):
    recipe, rows = selection_fixture()
    seen = []
    def reject(store, teacher, recipe, record, release):
        seen.append(record.id)
        return {"result": {"skills": [], "reason": "没有实际纠正。"}}
    monkeypatch.setattr("persona_data.loom.calibration_coverage.audit_history", reject)
    with pytest.raises(ValueError, match="three independent"):
        select_with_observation(None, None, rows, recipe, "release")
    assert len(seen) == len(set(seen)) == 3


def test_production_selection_is_order_independent_and_proof_bound(monkeypatch):
    recipe, rows = selection_fixture()
    recipe = recipe.model_copy(update={"production": production_recipe().production})
    donor = next(r for r in rows if r.plan.turns >= 7 and r.plan.history_skill == "信息不足")
    donor.messages[:4] = transcript().messages[:4]
    def accept(store, teacher, recipe, record, release):
        assert record.id == donor.id
        return {"record_id": record.id, "result": observation()}
    monkeypatch.setattr("persona_data.loom.calibration_coverage.audit_history", accept)
    pairs, multi, report = select_with_observation(None, None, rows, recipe, "release")
    observed = {donor.id: {"纠正误解"}}
    p2, m2 = select_calibration(list(reversed(rows)), recipe, observed=observed)
    assert [r.id for r in pairs] == [r.id for r in p2]
    assert [r.id for r in multi] == [r.id for r in m2]
    monkeypatch.setattr("persona_data.loom.calibration_coverage.verify_observed_receipt",
                        lambda *a: {"纠正误解"})
    assert verify_selection_coverage(None, recipe, rows, report, "release") == report
    report["multi"] = list(reversed(report["multi"]))
    report["id"] = digest({k: v for k, v in report.items() if k != "id"})
    with pytest.raises(ValueError, match="selection does not match"):
        verify_selection_coverage(None, recipe, rows, report, "release")
