"""Old outputs retain origin and may only replay an identical cached review."""
import json

import pytest
from test_loom_pilot import TurnTeacher
from test_loom_pipeline import record

from persona_data.loom import teacher as teacher_module
from persona_data.loom.contracts import OptimizationPolicy
from persona_data.loom.generation import review_dialogue
from persona_data.loom.optimization_carry import CacheOnlyTeacher, ReviewCacheMiss, carry_unchanged
from persona_data.loom.optimization_versions import fork_scenarios
from persona_data.loom.prompt_packing import MARKER
from persona_data.models import digest

pytest_plugins = ["test_loom_plan_versions"]


@pytest.fixture(params=["legacy_v1", "compact_v1"])
def prepared(versioned, request):
    store, source, target, teacher, plan, _ = versioned
    target = target.model_copy(update={"optimization": OptimizationPolicy()})
    binding = store.get("run_binding", source.id)
    original = record(plan.turns).model_copy(update={
        "id": plan.id + ":TEST-original", "plan": plan, "reviews": [],
        "persona_sha256": binding["persona_sha256"], "generation_call_ids": ["TEST-actor"]})
    calls = []
    class Producer:
        def generate(self, prompt, schema):
            calls.append(prompt)
            data = json.loads(prompt.split(MARKER, 1)[1])
            return TurnTeacher().call("review", "", data, schema)[0]
    producing_teacher = CacheOnlyTeacher(store, teacher.identity)
    producing_teacher.backend = Producer()
    producing_teacher.prompt_profile = request.param
    old = review_dialogue(store, producing_teacher, original)
    store.put("accepted", plan.id, old)
    e = store.get("evidence", "e1")
    style = {"plan_id": plan.id, "assistant_index": 0, "attempt": 0, "call_id": "TEST-actor",
             "run_fingerprint": binding["id"], "source_quote_origin": "canonical_evidence",
             "source_quote": e["quote"], "source_sha256": e["source_sha256"], "evidence_id": "e1"}
    store.put("actor_style", digest(style), style)
    fork_scenarios(store, source, target, teacher, "p1")
    return store, source, target, teacher, old, calls


def test_carry_replays_exact_review_without_new_calls_and_is_idempotent(prepared):
    store, source, target, teacher, old, calls = prepared
    first = carry_unchanged(store, source, target, teacher, "p1")
    assert first["carried_this_call"] == first["carried_dialogues"] == 1
    assert first["new_judgements"] == first["new_generation_calls"] == 0 and len(calls) == 1
    new = next(r for r in store.objects("accepted") if r["plan"]["id"].startswith(target.id + ":"))
    assert new["messages"] == old.model_dump()["messages"]
    assert new["annotations"] == old.model_dump()["annotations"]
    assert new["generation_call_ids"] == old.generation_call_ids
    source_audit = store.get("turn_review", old.id)
    assert store.get("turn_review", new["id"])["call_id"] == source_audit["call_id"]
    receipt = store.get("dialogue_reuse", new["id"])
    assert not receipt["new_teacher_judgement"] and "fresh_review" not in receipt
    assert receipt["source_record_sha256"] == digest(old.model_dump(mode="json"))
    assert carry_unchanged(store, source, target, teacher, "p1")["carried_this_call"] == 0


@pytest.mark.parametrize("damage", ["review_prompt", "missing_cache", "evidence", "teacher", "target_messages"])
def test_affected_outputs_are_not_carried_and_never_fall_back_to_network(prepared, monkeypatch, damage):
    store, source, target, teacher, old, calls = prepared
    if damage == "review_prompt":
        original = teacher_module.render_prompt
        monkeypatch.setattr(teacher_module, "render_prompt", lambda *a: original(*a) + "\nTEST changed review rules")
    elif damage == "missing_cache":
        cid = store.get("turn_review", old.id)["call_id"]
        with store.connection:
            store.connection.execute("DELETE FROM stages WHERE stage='teacher:independent_review'")
            store.connection.execute("DELETE FROM objects WHERE kind='teacher_call' AND id=?", (cid,))
    elif damage == "evidence":
        store.put("evidence", "new", {**store.get("evidence", "e1"), "id": "new"})
    elif damage == "teacher":
        teacher.identity = {"model": "changed"}
    else:
        get = store.get
        new_plan_id = target.id + old.plan.id[len(source.id):]
        monkeypatch.setattr(store, "get", lambda k, i: {**get(k, i), "opening": "TEST changed user"}
                            if (k, i) == ("plan", new_plan_id) else get(k, i))
    with pytest.raises((ValueError, ReviewCacheMiss)):
        carry_unchanged(store, source, target, teacher, "p1")
    assert not store.objects("dialogue_reuse") and len(calls) == 1
    assert not any(r["plan"]["id"].startswith(target.id + ":") for r in store.objects("accepted"))
