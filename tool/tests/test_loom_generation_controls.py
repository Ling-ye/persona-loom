"""Synthetic users advance independently and never pad an ended conversation."""
from copy import deepcopy

import pytest
from test_loom_pipeline import record, setup

from persona_data.loom.generation import (
    CharacterReply,
    GroundedCharacterReply,
    SimulatedUserReply,
    generate_dialogue,
)
from persona_data.loom.store import Store


class Teacher:
    def __init__(self, finish_early=False, bad_source=False):
        self.finish_early = finish_early
        self.bad_source = bad_source
        self.calls = []

    def call(self, purpose, instruction, data, schema):
        self.calls.append((purpose, deepcopy(data)))
        if schema is SimulatedUserReply:
            assert not {"behavior", "evidence", "songs", "previous_attempt_feedback"} & data.keys()
            assert data["history"][-1]["role"] == "assistant"
            closing = data["dialogue_phase"] == "closing"
            return schema(content="TEST 明天见" if closing or self.finish_early else "TEST 补充一个新细节",
                          conversation_finished=closing or self.finish_early), "user-call", "prompt"
        assert issubclass(schema, CharacterReply)
        annotation = record(1).annotations[0].model_dump(exclude={"assistant_index", "simulated_reaction"})
        if schema is GroundedCharacterReply:
            annotation.update(style_reference_id="S01", source_quote="TEST invented" if self.bad_source else "歌った。",
                              expression_action="TEST 具体回忆")
        return schema(content="ヰヰ参加公开演出。TEST ああ", **annotation), "character-call", "prompt"


@pytest.fixture
def source(tmp_path):
    store = Store(tmp_path / "store")
    persona = setup(store)
    plan = record(3).plan
    plan.run_fingerprint = "TEST-run"
    yield store, persona, plan
    store.connection.close()


def test_user_has_development_and_closing_phases_without_role_instructions(source):
    store, persona, plan = source
    teacher = Teacher()
    result = generate_dialogue(store, teacher, plan, persona)
    users = [data for purpose, data in teacher.calls if purpose == "user_turn"]
    assert [d["dialogue_phase"] for d in users] == ["developing", "closing"]
    assert [d["remaining_user_turns_after_this"] for d in users] == [1, 0]
    assert users[0]["history"][-1]["content"] == result.messages[2].content
    assert len(result.messages) == 7 and result.supervised_assistant_indices == [0, 1, 2]
    assert len(store.objects("actor_style")) == 3
    assert all(v["generator_annotation_only"] for v in store.objects("actor_style"))


def test_early_ending_is_rejected_before_padding_or_completion(source):
    store, persona, plan = source
    teacher = Teacher(finish_early=True)
    with pytest.raises(ValueError, match="premature_user_end"):
        generate_dialogue(store, teacher, plan, persona)
    assert len(store.objects("early_termination")) == 1
    assert not store.objects("generated")
    assert [purpose for purpose, _ in teacher.calls] == ["character_turn", "user_turn"]


def test_invented_actor_source_is_rejected_before_completion(source):
    store, persona, plan = source
    with pytest.raises(ValueError, match="invalid_actor_source_quote"):
        generate_dialogue(store, Teacher(bad_source=True), plan, persona)
    assert not store.objects("generated") and not store.objects("actor_style")


@pytest.mark.parametrize("reason,expected", [("chinese_not_natural", 100), ("overlength_retry_more_concise", 75)])
def test_only_length_failures_trigger_compaction_and_feedback_stays_on_character_side(source, reason, expected):
    store, persona, plan = source
    plan.turns = 12
    store.put("attempt_outcome", "TEST-outcome", {"plan_id": plan.id, "run_fingerprint": plan.run_fingerprint,
        "attempt": 0, "status": "rejected", "reasons": [reason]})
    teacher = Teacher()
    generate_dialogue(store, teacher, plan, persona, attempt=1)
    characters = [data for purpose, data in teacher.calls if purpose == "character_turn"]
    assert all(d["length_guidance"]["body_characters"] == expected for d in characters)
    assert characters[0]["previous_attempt_feedback"][0]["reasons"] == [reason]
