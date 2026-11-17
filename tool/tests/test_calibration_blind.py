from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from test_character_efficiency import efficient_recipe
from test_character_voice import voice_store as voice_store
from persona_data.loom.calibration_blind import (
    BatchDecision, pooled_inputs, unpack_context, validate_batch, judge_blind_pairs,
)
from persona_data.loom.character_authorization import register_authorization
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.store import write_json
from persona_data.loom.teacher import Teacher
from persona_data.models import Generation, digest


def context(number):
    return {"history": [{"role": "user", "content": f"任务{number}"}],
            "A": "博士，我先做这件事。", "B": "博士，我先看看。",
            "masked_style": {"A": "，我先做这件事。", "B": "，我先看看。"},
            "evidence": [{"id": str(number), "quote": "各自限定的事实", "uses": ["fact"]}],
            "voice_profile": {"directions": [{"id": "voice", "reference_ids": ["one"]}],
                "anchors": {"one": {"id": "source", "quote": "完全相同的原作表达" * 30, "uses": ["expression"]}}},
            "synthetic_actions_are_not_canon": True}


def test_pooling_round_trip_preserves_each_scope_and_shared_quotes():
    contexts = [(f"p{i}", context(i)) for i in range(4)]
    original = deepcopy(contexts)
    payload = pooled_inputs(contexts, {"split": "train"})
    assert len(payload["expression_pool"]) == 1
    assert all(unpack_context(payload, ident) == data for ident, data in contexts)
    assert contexts == original
    assert len(json.dumps(payload)) < len(json.dumps(contexts))


@pytest.mark.parametrize("ids", [[], ["p1", "p1"], ["p1", "other"], ["p1"]])
def test_missing_duplicate_extra_batch_decisions_fail(ids):
    result = BatchDecision.model_validate({"pairs": [{"pair_id": i, "winner": "tie", "reason": "fixture",
        "A_qualified": True, "B_qualified": True} for i in ids]})
    with pytest.raises(ValueError): validate_batch(result, ["p1", "p2"])


@pytest.fixture
def batch_fixture(voice_store, tmp_path, monkeypatch):
    store, character = voice_store
    recipe = efficient_recipe().model_copy(update={"character_id": character.id,
        "behavior_id": character.behavior_id, "scenario_families": character.scenario_families})
    class Backend:
        config = Generation(reasoning_effort="high", worker_profile="structured_v1")
        last_receipt = None
        def __init__(self): self.calls = []
        def generate(self, prompt, schema):
            data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
            self.calls.append(data)
            return schema.model_validate({"pairs": [{"pair_id": r["pair_id"], "winner": "tie",
                "reason": "两条都符合这组上下文。", "A_qualified": True, "B_qualified": True}
                for r in reversed(data["pairs"])]})
    teacher = Teacher(store, Backend())
    teacher.efficiency = recipe.optimization.efficiency
    teacher.prompt_profile = recipe.optimization.prompt_profile
    auth_path = tmp_path / "auth.json"
    write_json(auth_path, {"kind": "character_data_authorization_v1",
        "origin": "current_conversation_user_message", "user_statement": "Fixture delegated calibration",
        "reviewer": "agent", "scopes": ["data_admission", "data_calibration"],
        "model_human_review_authorized": False, "recipe_sha256": digest(recipe.model_dump()),
        "character_sha256": character.fingerprint})
    auth = register_authorization(store, recipe, auth_path)
    pairs, mapping, originals = [], {}, {}
    for i in range(10):
        ident, rid = f"p{i}", f"record{i}"
        data = context(i)
        pairs.append({"id": ident, "history": data["history"], "A": data["A"], "B": data["B"],
                      "winner": None, "reason": ""})
        mapping[ident] = {"record_id": rid, "A": "original", "B": "alternative",
                          "teacher_reason": "MUST_NOT_LEAK", "teacher_winner": "A"}
        originals[rid] = {"id": rid, "number": i, "plan": {"split": "train" if i < 6 else "validation"}}
    def audit(store, character, original):
        c = context(original["number"])
        return {"messages": [], "style_view": [], **{k: v for k, v in c.items()
            if k not in {"history", "A", "B", "masked_style"}}}
    monkeypatch.setattr("persona_data.loom.calibration_blind.audit_input", audit)
    return store, teacher, recipe, character, pairs, mapping, originals, auth


def test_batches_keep_partitions_blinding_individual_receipts_and_resume(batch_fixture):
    args = batch_fixture
    store, teacher, recipe, character, pairs, mapping, originals, auth = args
    labels = judge_blind_pairs(*args)
    assert len(teacher.backend.calls) == 3 and len(labels) == 10
    assert len(store.objects("character_blind_review")) == 10
    for call in teacher.backend.calls:
        assert len(call["pairs"]) <= 4
        split = call["review_binding"]["split"]
        assert all(originals[mapping[p["pair_id"]]["record_id"]]["plan"]["split"] == split for p in call["pairs"])
        assert "MUST_NOT_LEAK" not in json.dumps(call)
    assert labels == judge_blind_pairs(*args)
    assert labels == judge_blind_pairs(*args, verify_only=True)
    assert len(teacher.backend.calls) == 3
    assert all(r["original_accepted"] for r in labels)


def test_missing_authorization_stops_before_batch_call(batch_fixture):
    args = list(batch_fixture);args[-1] = "wrong"
    with pytest.raises(ValueError): judge_blind_pairs(*args)
    assert not args[1].backend.calls


def test_changed_candidates_do_not_reuse_earlier_blind_verdict(batch_fixture):
    args = batch_fixture
    judge_blind_pairs(*args)
    args[4][0]["A"] = "changed candidate"
    with pytest.raises(ValueError): judge_blind_pairs(*args, verify_only=True)
    assert len(args[1].backend.calls) == 3


def test_replay_rejects_receipt_that_disagrees_with_actual_call(batch_fixture):
    store = batch_fixture[0]
    judge_blind_pairs(*batch_fixture)
    row = store.connection.execute("select id,payload from objects where kind='character_blind_review' limit 1").fetchone()
    changed = json.loads(row[1]);changed["A_qualified"] = False
    store.connection.execute("update objects set payload=? where kind='character_blind_review' and id=?",
                             (json.dumps(changed), row[0]))
    with pytest.raises(ValueError, match="differs"):
        judge_blind_pairs(*batch_fixture, verify_only=True)
