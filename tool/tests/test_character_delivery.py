"""Teacher-only preparation must not change supervision, history, or old hashes."""
from types import SimpleNamespace

import pytest
import yaml
from test_character_voice import voice_config, voice_plan

from persona_data.loom.character import character_for
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.contracts import CharacterPack, PersonaSpec
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher
from persona_data.models import digest


@pytest.fixture
def delivery_store(tmp_path):
    path, config = voice_config(tmp_path)
    config["character"]["delivery_strategy"] = "source_choice_v1"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with Store(tmp_path / "delivery") as store:
        prepare_character(store, path)
        yield store, character_for(store, character_id=config["character"]["id"])


def reply(schema, reference="S02"):
    return schema.model_validate(dict(content="我想和您一起把这两项做好。",
        public_claims=[], lyric_song_id=None, lyric_text=None, traits=[], distinctive_trait=None,
        style_reference_id=reference, expression_action="明确表达愿意共同完成当前事项。"))


class CausalTeacher:
    def __init__(self):
        self.calls = []

    def call(self, purpose, instruction, data, schema):
        self.calls.append((purpose, instruction, data))
        if purpose == "character_delivery_v1":
            assert "possible_changes" not in data and "ending" not in data
            assert "FUTURE_SENTINEL" not in str(data)
            value = schema.model_validate(dict(mode="personal", reference_ids=["S02"],
                personal_stake="想和眼前的同伴分担当前任务。", speaking_move="TEACHER_ONLY_INTENT"))
        elif purpose == "character_turn":
            assert list(data["style_references"]) == ["S02"]
            assert data["voice_guidance"][0]["reference_ids"] == ["S02"]
            assert len(data["evidence"]) == 1
            value = reply(schema)
        elif purpose == "user_turn":
            value = schema.model_validate(dict(content="我更正一下，已经完成了一项。", conversation_finished=True))
        else:
            raise AssertionError(purpose)
        return value, digest([purpose, data]), "fixture-prompt"


def test_two_turn_preparation_is_causal_and_teacher_only(delivery_store):
    store, character = delivery_store
    plan = voice_plan(store, character).model_copy(update={
        "turns": 2, "development": ["FUTURE_SENTINEL"], "ending": "FUTURE_SENTINEL"})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = CausalTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    assert [purpose for purpose, _, _ in teacher.calls] == [
        "character_delivery_v1", "character_turn", "user_turn",
        "character_delivery_v1", "character_turn"]
    preparations = [data for purpose, _, data in teacher.calls if purpose == "character_delivery_v1"]
    assert [len(data["messages"]) for data in preparations] == [1, 3]
    assert preparations[1]["messages"][1]["content"] == record.messages[1].content
    assert "TEACHER_ONLY_INTENT" not in str([m.model_dump() for m in record.messages])
    assert all(m.role in {"user", "assistant"} for m in record.messages)
    assert record.supervised_assistant_indices == [0, 1]
    receipts = store.objects("character_delivery")
    assert len(receipts) == 2
    assert all(r["generator_preparation_only"] and not r["canonical_fact"] and not r["review_decision"]
               for r in receipts)
    assert {r["call_id"] for r in receipts} <= set(record.generation_call_ids)
    assert all(r["evidence_ids"] != plan.evidence_ids for r in receipts)

    class ReviewProbe:
        def call(self, purpose, instruction, data, schema):
            assert purpose == "independent_review"
            assert "delivery_choice" not in data and "TEACHER_ONLY_INTENT" not in str(data)
            raise RuntimeError("review input inspected")

    with pytest.raises(RuntimeError, match="review input inspected"):
        review_dialogue(store, ReviewProbe(), record)


def test_completed_preparation_reused_after_actor_interruption(delivery_store):
    store, character = delivery_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class Backend:
        config = SimpleNamespace(model="fixture", reasoning_effort="low")
        preparations = 0
        actor_calls = 0

        def generate(self, prompt, schema):
            if "mode" in schema.model_fields:
                self.preparations += 1
                return schema.model_validate(dict(mode="personal", reference_ids=["S02"],
                    personal_stake="愿意一起完成眼前的任务。", speaking_move="简短说明自己愿意承担的部分。"))
            self.actor_calls += 1
            if self.actor_calls == 1:
                raise RuntimeError("simulated interruption after preparation")
            return reply(schema)

    backend = Backend()
    with pytest.raises(RuntimeError, match="simulated interruption"):
        generate_dialogue(store, Teacher(store, backend), plan, persona)
    record = generate_dialogue(store, Teacher(store, backend), plan, persona)
    assert backend.preparations == 1 and backend.actor_calls == 2
    assert len(store.objects("character_delivery")) == 1
    assert len(record.generation_call_ids) == 2


@pytest.mark.parametrize("change", [
    {"reference_ids": ["S99"]},
    {"reference_ids": ["S02", "S02"]},
    {"personal_stake": ""},
    {"mode": "functional"},
])
def test_invalid_preparation_cannot_reach_actor(delivery_store, change):
    store, character = delivery_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class InvalidTeacher:
        def call(self, purpose, instruction, data, schema):
            assert purpose == "character_delivery_v1"
            return schema.model_validate({**dict(mode="personal", reference_ids=["S02"],
                personal_stake="愿意一起完成任务。", speaking_move="简短承接。"), **change}), "call", "prompt"

    with pytest.raises(ValueError):
        generate_dialogue(store, InvalidTeacher(), plan, persona)
    assert not store.objects("generated") and not store.objects("character_delivery")


def test_functional_preparation_does_not_force_personal_stakes(delivery_store):
    store, character = delivery_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class FunctionalTeacher(CausalTeacher):
        def call(self, purpose, instruction, data, schema):
            if purpose == "character_delivery_v1":
                self.calls.append((purpose, instruction, data))
                return schema.model_validate(dict(mode="functional", reference_ids=["S02"],
                    personal_stake="", speaking_move="准确核对当前数量，简短回答。")), "functional-preparation", "prompt"
            return super().call(purpose, instruction, data, schema)

    record = generate_dialogue(store, FunctionalTeacher(), plan, persona)
    assert record.messages[-1].role == "assistant"
    assert store.objects("character_delivery")[0]["personal_stake"] == ""


def test_delivery_option_absence_keeps_legacy_character_bytes(tmp_path):
    _, config = voice_config(tmp_path)
    old = CharacterPack.model_validate(config["character"])
    raw = old.model_dump(mode="json")
    assert "delivery_strategy" not in raw
    explicit = CharacterPack.model_validate({**raw, "delivery_strategy": None})
    assert digest(explicit.model_dump(mode="json")) == digest(raw)
    configured = CharacterPack.model_validate({**raw, "delivery_strategy": "source_choice_v1"})
    assert configured.fingerprint != old.fingerprint
    with pytest.raises(ValueError, match="requires a voice profile"):
        CharacterPack.model_validate({**raw, "voice_facets": [], "delivery_strategy": "source_choice_v1"})

def test_functional_preparation_cannot_approve_a_generic_reply(delivery_store):
    from test_character_voice import GenericReviewTeacher

    store, character = delivery_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class FunctionalTeacher(CausalTeacher):
        def call(self, purpose, instruction, data, schema):
            if purpose == "character_delivery_v1":
                return schema.model_validate(dict(mode="functional", reference_ids=["S02"],
                    personal_stake="", speaking_move="核对数量。")), "functional-only", "prompt"
            return super().call(purpose, instruction, data, schema)

    record = generate_dialogue(store, FunctionalTeacher(), plan, persona)
    reviewed = review_dialogue(store, GenericReviewTeacher(), record)
    assert not reviewed.reviews[-1].accepted
    assert store.get("turn_review", record.id)["voice_assessment"]["decision"] == "generic"


def test_generation_and_audits_share_one_task_boundary(delivery_store):
    from persona_data.loom.character_data_review import audit_instruction
    from persona_data.loom.character_prompts import FUNCTIONAL_TASK_POLICY, instruction

    store, character = delivery_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = CausalTeacher()
    generate_dialogue(store, teacher, plan, persona)
    preparation = next(call for call in teacher.calls if call[0] == "character_delivery_v1")
    assert FUNCTIONAL_TASK_POLICY in preparation[1]
    assert FUNCTIONAL_TASK_POLICY in instruction(character, "review")
    assert FUNCTIONAL_TASK_POLICY in audit_instruction(character)
