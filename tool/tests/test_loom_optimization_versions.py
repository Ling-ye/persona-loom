"""Optimization forks keep scenario provenance, never relabel old outputs."""
import pytest

from persona_data.loom import pilot
from persona_data.loom.contracts import OptimizationPolicy
from persona_data.loom.optimization_versions import fork_scenarios

pytest_plugins = ["test_loom_plan_versions"]


def test_fork_is_idempotent_and_preserves_source_scenario(versioned):
    store, source, target, teacher, old, _ = versioned
    target = target.model_copy(update={"optimization": OptimizationPolicy()})
    result = fork_scenarios(store, source, target, teacher, "p1")
    assert result == fork_scenarios(store, source, target, teacher, "p1")
    assert result["reused_plans"] == 1 and result["generated_dialogues_reused"] == 0
    assert not store.objects("accepted")
    new = store.get("plan", target.id + old.id[len(source.id):])
    assert new["opening"] == old.opening and new["evidence_ids"] == old.evidence_ids
    assert new["context"] == old.context.model_dump(mode="json")
    assert store.get("plan", old.id) == old.model_dump(mode="json")


@pytest.mark.parametrize("damage", ["facts", "teacher", "recipe", "review", "planner", "context", "reservation"])
def test_fork_rejects_changed_sources_and_boundaries(versioned, monkeypatch, damage):
    store, source, target, teacher, old, hashes = versioned
    target = target.model_copy(update={"optimization": OptimizationPolicy()})
    if damage == "facts":
        store.put("evidence", "new", {**store.get("evidence", "e1"), "id": "new"})
    elif damage == "teacher":
        teacher.identity = {"model": "different"}
    elif damage == "recipe":
        target = target.model_copy(update={"seed": 99})
    elif damage in ("planner", "context"):
        file = "planning.py" if damage == "planner" else "context.py"
        monkeypatch.setattr(pilot, "file_hash", lambda p: "x" * 64 if p.name == file else hashes(p))
    elif damage == "reservation":
        monkeypatch.setattr(pilot, "reservations", lambda *a: {"suite_sha256": "changed"})
    else:
        objects = store.objects
        monkeypatch.setattr(store, "objects", lambda k: [{**r, "evidence_fit": False} for r in objects(k)]
                            if k == "plan_fit" else objects(k))
    with pytest.raises(ValueError):
        fork_scenarios(store, source, target, teacher, "p1")
    assert not store.objects("plan_reuse")
