"""Only unchanged, audited synthetic scenarios may cross generation versions."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_loom_pipeline import record, setup

from persona_data.loom import pilot
from persona_data.loom.cli import recipe_at
from persona_data.loom.plan_versions import reuse_plans
from persona_data.loom.planning import Planned
from persona_data.loom.store import Store
from persona_data.models import digest


@pytest.fixture
def versioned(tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    persona = setup(store)
    store.put("interaction", "i1", {"id": "i1", "evidence_id": "e1"})
    store.put("song", "s2", {"work_id": "s2", "title": "TEST", "full_text": "TEST"})
    source = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r3.yaml")
    target = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r4.yaml")
    teacher = SimpleNamespace(identity={"model": "TEST", "effort": "TEST"})
    monkeypatch.setattr(pilot, "reservations", lambda *a: {"suite_sha256": "TEST"})
    binding = pilot.run_binding(store, source, persona, teacher)
    slot = next(s for s in pilot.quota_slots(source) if s["turns"] == 1)
    r = record(1)
    r.plan = r.plan.model_copy(update={k: v for k, v in slot.items() if k != "natural"})
    r.plan.run_fingerprint = binding["id"]
    r.plan.interaction_ids = ["i1"]
    store.put("plan", r.plan.id, r.plan)
    proposal = Planned(slot_id=r.plan.id, **r.plan.model_dump(include={"user_goal", "opening", "user_background",
        "emotional_cues", "development", "ending", "context"}), fact_ids=["F01"], evidence_fit="TEST evidence fit")
    store.put("teacher_call", "proposal", {"result": proposal.model_dump(mode="json")})
    store.put("plan_provenance", r.plan.id, {"call_id": "proposal", "evidence_fit": proposal.evidence_fit,
                                           "natural": slot["natural"], "run_fingerprint": binding["id"]})
    fit = {"slot_id": r.plan.id, "plan_sha256": digest(proposal.model_dump(mode="json")),
           "fact_selection": {"F01": "e1"}, "call_id": "fit", **dict.fromkeys(("evidence_fit",
               "distinct_situation", "user_role_integrity", "category_fit", "history_skill_fit"), True)}
    store.put("plan_fit", "fit", fit)
    original_hash = pilot.file_hash
    monkeypatch.setattr(pilot, "file_hash", lambda p: "f" * 64 if p.name == "generation.py" else original_hash(p))
    yield store, source, target, teacher, r.plan, original_hash
    store.connection.close()


def test_reuse_is_scenario_only_bound_and_idempotent(versioned):
    store, source, target, teacher, old, _ = versioned
    first = reuse_plans(store, source, target, teacher, "p1")
    assert first == reuse_plans(store, source, target, teacher, "p1")
    assert first["reused_plans"] == 1 and first["generated_dialogues_reused"] == 0
    new = store.get("plan", target.id + old.id[len(source.id):])
    assert new["opening"] == old.opening and new["evidence_ids"] == old.evidence_ids
    assert new["run_fingerprint"] != old.run_fingerprint
    assert len(store.objects("plan_reuse")) == 1
    assert not store.objects("accepted") and not store.objects("generated")


@pytest.mark.parametrize("damage", ["recipe", "teacher", "evidence", "planner", "unchanged_generation", "review"])
def test_reuse_rejects_changed_planning_boundaries(versioned, monkeypatch, damage):
    store, source, target, teacher, _, original_hash = versioned
    if damage == "recipe":
        target = target.model_copy(update={"cutoff_len": 2048})
    elif damage == "teacher":
        teacher.identity = {"model": "OTHER", "effort": "TEST"}
    elif damage == "evidence":
        value = store.get("evidence", "e1")
        store.put("evidence", "e2", {**value, "id": "e2"})
    elif damage == "planner":
        monkeypatch.setattr(pilot, "file_hash", lambda p: "f" * 64
                            if p.name in {"planning.py", "generation.py"} else original_hash(p))
    elif damage == "unchanged_generation":
        monkeypatch.setattr(pilot, "file_hash", original_hash)
    else:
        objects = store.objects
        monkeypatch.setattr(store, "objects", lambda kind: [{**r, "user_role_integrity": False}
                            for r in objects(kind)] if kind == "plan_fit" else objects(kind))
    with pytest.raises(ValueError):
        reuse_plans(store, source, target, teacher, "p1")
    assert not store.objects("plan_reuse")
    assert not any(r["id"].startswith(target.id + ":") for r in store.objects("plan"))
