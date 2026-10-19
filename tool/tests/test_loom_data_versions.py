"""Preserve qualified data across planner fixes without claiming new generations."""
import pytest
from test_loom_pipeline import approved, record

from persona_data.loom import data_versions, pilot
from persona_data.loom.plan_versions import reuse_plans
from persona_data.loom.release import carried_history
from persona_data.loom.store import Store
from persona_data.models import digest

pytest_plugins = ["test_loom_plan_versions"]


def source_dialogue(store, plan, binding):
    r = record(plan.turns).model_copy(update={"plan": plan, "generation_call_ids": ["actor"],
        "persona_sha256": binding["persona_sha256"]})
    store.put("accepted", plan.id, r)
    audit = {"record_sha256": digest(r.model_copy(update={"reviews": []}).model_dump(mode="json")),
             "call_id": "source-review", "turns": [dict(assistant_index=i, **dict.fromkeys(data_versions.TURN_KEYS, True))
                                                       for i in range(plan.turns)]}
    store.put("turn_review", r.id, audit)
    evidence = store.get("evidence", "e1")
    for i in range(plan.turns):
        style = {"plan_id": plan.id, "assistant_index": i, "attempt": 0, "call_id": "actor",
                 "run_fingerprint": binding["id"], "source_quote_origin": "canonical_evidence",
                 "source_quote": evidence["quote"], "source_sha256": evidence["source_sha256"], "evidence_id": "e1"}
        store.put("actor_style", digest(style), style)
    return r


def mock_review(monkeypatch, calls, accepted=True):
    def review(store, teacher, candidate):
        calls.append(candidate)
        judgment = approved().model_copy(update={"factual_support": accepted})
        result = candidate.model_copy(update={"reviews": [judgment]})
        store.put("reviewed", result.id, result)
        store.put("turn_review", result.id, {"record_sha256": digest(candidate.model_dump(mode="json")),
            "turns": [dict(assistant_index=i, **dict.fromkeys(data_versions.TURN_KEYS, accepted))
                      for i in range(candidate.plan.turns)]})
        return result
    monkeypatch.setattr(data_versions, "review_dialogue", review)


def planning_only(monkeypatch, original_hash):
    monkeypatch.setattr(pilot, "file_hash", lambda p: "e" * 64 if p.name == "planning.py" else original_hash(p))


def test_carry_requires_new_review_preserves_text_and_resumes(versioned, monkeypatch):
    store, source, target, teacher, plan, original_hash = versioned
    old = source_dialogue(store, plan, store.get("run_binding", source.id))
    planning_only(monkeypatch, original_hash)
    calls = []
    mock_review(monkeypatch, calls)
    initial = data_versions.carry_reviewed_data(store, source, target, teacher, "p1", review_limit=0)
    assert initial["carried_plans"] == 1 and initial["fresh_reviewed"] == 0
    assert not any(r["plan"]["id"].startswith(target.id + ":") for r in store.objects("accepted"))
    result = data_versions.carry_reviewed_data(store, source, target, teacher, "p1")
    assert result["carried_dialogues_accepted"] == 1 and result["new_dialogue_generations_claimed"] == 0
    new = next(r for r in store.objects("accepted") if r["plan"]["id"].startswith(target.id + ":"))
    assert new["messages"] == old.model_dump(mode="json")["messages"]
    assert new["annotations"] == old.model_dump(mode="json")["annotations"]
    assert new["supervised_assistant_indices"] == [0]
    assert new["generation_call_ids"] == ["actor"] and not store.objects("generated")
    assert new["lineage"][-1]["parent_ids"] == [old.id]
    assert len(calls) == 1 and calls[0].reviews == []
    assert store.get("accepted", plan.id) == old.model_dump(mode="json")
    again = data_versions.carry_reviewed_data(store, source, target, teacher, "p1")
    assert again["fresh_reviews_this_call"] == 0 and len(calls) == 1


def test_failed_fresh_review_is_never_promoted(versioned, monkeypatch):
    store, source, target, teacher, plan, original_hash = versioned
    source_dialogue(store, plan, store.get("run_binding", source.id))
    planning_only(monkeypatch, original_hash)
    mock_review(monkeypatch, [], accepted=False)
    result = data_versions.carry_reviewed_data(store, source, target, teacher, "p1")
    assert result["carried_dialogues_rejected"] == 1
    assert not any(r["plan"]["id"].startswith(target.id + ":") for r in store.objects("accepted"))
    assert store.objects("dialogue_reuse")[0]["human_review"] is False


@pytest.mark.parametrize("damage", ["generation", "teacher", "evidence", "review", "actor", "messages"])
def test_carry_rejects_affected_or_unverifiable_sources(versioned, monkeypatch, damage):
    store, source, target, teacher, plan, original_hash = versioned
    source_dialogue(store, plan, store.get("run_binding", source.id))
    planning_only(monkeypatch, original_hash)
    if damage == "generation":
        monkeypatch.setattr(pilot, "file_hash", lambda p: "e" * 64
                            if p.name in {"generation.py", "planning.py"} else original_hash(p))
    elif damage == "teacher":
        teacher.identity = {"model": "OTHER"}
    elif damage == "evidence":
        store.put("evidence", "new", {**store.get("evidence", "e1"), "id": "new"})
    elif damage == "review":
        original_get = store.get
        monkeypatch.setattr(store, "get", lambda k, i: {**original_get(k, i), "record_sha256": "changed"}
                            if k == "turn_review" else original_get(k, i))
    elif damage == "actor":
        original_objects = store.objects
        monkeypatch.setattr(store, "objects", lambda k: [] if k == "actor_style" else original_objects(k))
    else:
        original_objects = store.objects
        monkeypatch.setattr(store, "objects", lambda k: [{**r, "messages": [*r["messages"][:-1],
            {"role": "assistant", "content": "changed"}]} for r in original_objects(k)]
                            if k == "accepted" else original_objects(k))
    mock_review(monkeypatch, [])
    with pytest.raises(ValueError):
        data_versions.carry_reviewed_data(store, source, target, teacher, "p1")
    assert not store.objects("dialogue_reuse")


def test_carry_resolves_prior_scenario_reuse_chain(versioned, monkeypatch):
    store, source, middle, teacher, plan, original_hash = versioned
    reuse_plans(store, source, middle, teacher, "p1")
    from persona_data.loom.contracts import ScenarioPlan
    middle_plan = ScenarioPlan.model_validate(store.get("plan", middle.id + plan.id[len(source.id):]))
    source_dialogue(store, middle_plan, store.get("run_binding", middle.id))
    target = middle.model_copy(update={"id": middle.id + "-planner"})
    monkeypatch.setattr(pilot, "file_hash", lambda p: "e" * 64 if p.name == "planning.py"
                        else "f" * 64 if p.name == "generation.py" else original_hash(p))
    mock_review(monkeypatch, [])
    result = data_versions.carry_reviewed_data(store, middle, target, teacher, "p1")
    assert result["carried_dialogues_accepted"] == 1
    receipt = store.get("plan_reuse", target.id + plan.id[len(source.id):])
    assert receipt["source_reuse_chain"][0]["source_plan_id"] == plan.id
    assert receipt["base_plan"]["id"] == plan.id


def test_publication_keeps_shared_ancestor_receipts_once(tmp_path):
    with Store(tmp_path) as store:
        for recipe, target, parent in (("r1", "one", "base"), ("r2", "two", "one"),
                                       ("r3", "three-a", "two"), ("r3", "three-b", "two")):
            store.put("dialogue_reuse", target, {"recipe_id": recipe, "target_record_id": target,
                                               "source_record_id": parent})
        for recipe in ("r1", "r2", "r3"):
            store.put("data_reuse_binding", recipe, {"recipe_id": recipe})
        ancestors, bindings = carried_history(store, "r3")
        assert {r["target_record_id"] for r in ancestors} == {"one", "two"}
        assert {r["recipe_id"] for r in bindings} == {"r1", "r2"}


def test_cyclic_ancestor_receipts_block_publication(tmp_path):
    with Store(tmp_path) as store:
        for recipe, target, parent in (("r2", "two", "one"), ("r1", "one", "two")):
            store.put("dialogue_reuse", target, {"recipe_id": recipe, "target_record_id": target,
                                               "source_record_id": parent})
        with pytest.raises(ValueError, match="Cyclic"):
            carried_history(store, "r2")
