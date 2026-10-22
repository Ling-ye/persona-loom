"""An approved opening repair cannot reset or relabel the source experiment."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_loom_pilot import TurnTeacher
from test_loom_pipeline import record, setup

from persona_data.loom import pilot, scenario_revision
from persona_data.loom.cli import recipe_at
from persona_data.loom.data_versions import FIT_KEYS, _source_plan
from persona_data.loom.generation import review_dialogue
from persona_data.loom.optimization_carry import CacheOnlyTeacher
from persona_data.loom.planning import Planned
from persona_data.loom.prompt_packing import MARKER
from persona_data.loom.scenario_revision import export_revision_history, prepare_revision, validate_revision
from persona_data.loom.store import Store, read_rows
from persona_data.models import digest


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    with Store(tmp_path / "store") as store:
        persona = setup(store)
        store.put("interaction", "i1", {"id": "i1", "evidence_id": "e1"})
        source = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r15.yaml").model_copy(
            update={"id": "TEST-source", "behavior_id": "custom_strict_v1"})
        target = source.model_copy(update={"id": "TEST-repair"})
        calls = []
        class Backend:
            config = SimpleNamespace(model_dump=lambda **_: {})
            allow_fit = True

            def generate(self, prompt, schema):
                calls.append(schema.__name__)
                if schema.__name__ == "PlanFit":
                    return schema(**dict.fromkeys(FIT_KEYS, self.allow_fit), reason="TEST fit")
                data = json.loads(prompt.split(MARKER, 1)[1])
                return TurnTeacher().call("review", "", data, schema)[0]
        teacher = CacheOnlyTeacher(store, {"model": "TEST", "effort": "high"})
        teacher.backend = Backend()
        monkeypatch.setattr(pilot, "reservations", lambda *a: {"suite_sha256": "TEST"})
        binding = pilot.run_binding(store, source, persona, teacher)
        chosen = [s for s in pilot.quota_slots(source) if s["turns"] == 1 and s["split"] == "train"][:2]
        suffixes = [s["id"][len(source.id):] for s in chosen]
        monkeypatch.setattr(scenario_revision, "quota_slots", lambda r: [s for s in pilot.quota_slots(r)
                                                                       if s["id"][len(r.id):] in suffixes])
        plans = []
        for number, slot in enumerate(chosen):
            plan = record(1).plan.model_copy(update={**{k: v for k, v in slot.items() if k != "natural"},
                "run_fingerprint": binding["id"], "interaction_ids": ["i1"], "opening": f"TEST opening {number}"})
            proposal = Planned(slot_id=plan.id, **plan.model_dump(include={"user_goal", "opening", "user_background",
                "emotional_cues", "development", "ending", "context"}), fact_ids=["F01"], evidence_fit="TEST")
            store.put("plan", plan.id, plan)
            store.put("teacher_call", f"plan-{number}", {"result": proposal.model_dump(mode="json")})
            store.put("plan_provenance", plan.id, {"call_id": f"plan-{number}", "run_fingerprint": binding["id"]})
            fit = {"slot_id": plan.id, "plan_sha256": digest(proposal.model_dump(mode="json")),
                   "fact_selection": {"F01": "e1"}, "call_id": f"fit-{number}", **dict.fromkeys(FIT_KEYS, True)}
            store.put("plan_fit", f"fit-{number}", fit)
            plans.append(plan)
        original = record(1).model_copy(update={"id": source.id + ":original", "plan": plans[0], "reviews": [],
            "persona_sha256": binding["persona_sha256"], "generation_call_ids": ["TEST-actor"]})
        accepted = review_dialogue(store, teacher, original)
        store.put("accepted", plans[0].id, accepted)
        e = store.get("evidence", "e1")
        style = {"plan_id": plans[0].id, "assistant_index": 0, "attempt": 0, "call_id": "TEST-actor",
                 "run_fingerprint": binding["id"], "source_quote_origin": "canonical_evidence",
                 "source_quote": e["quote"], "source_sha256": e["source_sha256"], "evidence_id": "e1"}
        store.put("actor_style", digest(style), style)
        for i in range(3):
            store.put("attempt_outcome", f"reject-{i}", {"recipe_id": source.id, "plan_id": plans[1].id,
                      "attempt": i, "status": "rejected", "record_id": plans[1].id + f":attempt:{i}"})
        approval = {"approved": True, "actor": "user", "target_recipe_id": target.id,
                    "target_recipe_sha256": digest(target.model_dump(mode="json")),
                    "source_run_fingerprint": binding["id"], "source_plan_id": plans[1].id,
                    "source_plan_sha256": digest(plans[1].model_dump(mode="json")),
                    "original_opening": plans[1].opening, "replacement_opening": "TEST scoped diary then chat"}
        yield store, source, target, teacher, approval, accepted, calls


def test_repair_preserves_originals_replays_exact_reviews_and_resumes(prepared, tmp_path):
    store, source, target, teacher, approval, accepted, calls = prepared
    before = {k: store.objects(k) for k in ("plan", "accepted", "attempt_outcome")}
    result = prepare_revision(store, source, target, teacher, "p1", approval)
    assert result["complete"] and result["reused_dialogues"] == 1 and not result["sft_started"]
    assert calls == ["TurnVerdicts", "PlanFit"]
    new = next(r for r in store.objects("accepted") if r["plan"]["id"].startswith(target.id))
    assert new["messages"] == accepted.model_dump(mode="json")["messages"]
    assert new["annotations"] == accepted.model_dump(mode="json")["annotations"]
    assert store.get("turn_review", new["id"])["call_id"] == store.get("turn_review", accepted.id)["call_id"]
    raw = store.get("plan", result["revised_plan_id"])
    assert raw["opening"] == approval["replacement_opening"]
    assert _source_plan(store, raw)[1]["slot_id"] == raw["id"]
    assert not any(r["plan"]["id"] == raw["id"] for r in store.objects("accepted"))
    assert prepare_revision(store, source, target, teacher, "p1", approval) == result
    assert calls == ["TurnVerdicts", "PlanFit"]
    for kind, values in before.items():
        assert all(v in store.objects(kind) for v in values)
    output = tmp_path / "export"
    output.mkdir()
    export_revision_history(store, target, output)
    assert len(read_rows(output / "source-attempt-outcome.jsonl")) == 3
    assert json.loads((output / "scenario-revision-binding.json").read_text())["approval"] == approval


@pytest.mark.parametrize("damage", ["approval", "plan_hash", "recipe", "source_missing", "budget", "fit"])
def test_invalid_revisions_never_accept_the_repaired_slot(prepared, damage, monkeypatch):
    store, source, target, teacher, approval, _, _ = prepared
    approval = dict(approval)
    if damage == "approval":
        approval["approved"] = False
    elif damage == "plan_hash":
        approval["source_plan_sha256"] = "changed"
    elif damage == "recipe":
        approval["target_recipe_sha256"] = "changed"
    elif damage in {"source_missing", "budget"}:
        original = store.objects
        kind = "accepted" if damage == "source_missing" else "attempt_outcome"
        monkeypatch.setattr(store, "objects", lambda k: [] if k == kind else original(k))
    else:
        teacher.backend.allow_fit = False
    with pytest.raises(ValueError):
        prepare_revision(store, source, target, teacher, "p1", approval)
    assert not store.objects("plan_revision")
    assert len(store.objects("attempt_outcome")) == (0 if damage == "budget" else 3)


@pytest.mark.parametrize("field", ["opening", "evidence_ids", "turns", "run_fingerprint"])
def test_revised_plan_tampering_is_detected(prepared, field):
    store, source, target, teacher, approval, _, _ = prepared
    result = prepare_revision(store, source, target, teacher, "p1", approval)
    raw = store.get("plan", result["revised_plan_id"])
    raw[field] = {"opening": "changed", "evidence_ids": [], "turns": 2, "run_fingerprint": "changed"}[field]
    with pytest.raises(ValueError):
        validate_revision(store, raw)
