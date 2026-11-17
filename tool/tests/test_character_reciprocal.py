"""Optional reciprocal generation retains causal input, review gates and old hashes."""
import json
from types import SimpleNamespace

import pytest
import yaml
from test_character_delivery import reply
from test_character_voice import GenericReviewTeacher, voice_config, voice_plan

from persona_data.loom.character import character_for
from persona_data.loom.character_data_review import audit_instruction
from persona_data.loom.character_delivery import prior_style_choices
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.character_prompts import RESPONSIVE_PLANNER, RESPONSIVE_USER, instruction
from persona_data.loom.contracts import CharacterPack, OptimizationPolicy, PersonaSpec
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher
from persona_data.models import digest


@pytest.fixture
def reciprocal_store(tmp_path):
    path, config = voice_config(tmp_path)
    config["character"].update(delivery_strategy="source_choice_v2",
                               conversation_strategy="responsive_user_v1")
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with Store(tmp_path / "reciprocal") as store:
        prepare_character(store, path)
        yield store, character_for(store, character_id=config["character"]["id"])


class ReciprocalTeacher:
    def __init__(self):
        self.calls = []

    def call(self, purpose, prompt, data, schema):
        self.calls.append((purpose, prompt, data))
        if purpose == "character_delivery_v2":
            assert "FUTURE_SENTINEL" not in str(data)
            assert not {"plan", "possible_changes", "ending"} & set(data)
            value = schema.model_validate(dict(mode="personal", reference_ids=["S02"],
                personal_stake="PREPARATION_ONLY_SENTINEL", speaking_move="一起完成当前事项。"))
        elif purpose == "character_turn":
            value = reply(schema)
            value.expression_action = "ACTUAL_ACTION_" + str(len(data["messages"]) // 2)
        elif purpose == "user_turn":
            assert RESPONSIVE_USER in prompt
            value = schema.model_validate(dict(content="我已经完成自己的那一项了。",
                conversation_finished=data["dialogue_phase"] == "closing"))
        else:
            raise AssertionError(purpose)
        return value, digest([purpose, data]), "fixture-prompt"


def test_actual_style_history_reaches_only_future_teacher_calls(reciprocal_store):
    store, character = reciprocal_store
    plan = voice_plan(store, character).model_copy(update={
        "turns": 3, "development": ["FUTURE_SENTINEL"], "ending": "FUTURE_SENTINEL"})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = ReciprocalTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    preparations = [data for purpose, _, data in teacher.calls if purpose == "character_delivery_v2"]
    assert [len(d["messages"]) for d in preparations] == [1, 3, 5]
    assert [len(d["recent_style_choices"]) for d in preparations] == [0, 1, 2]
    assert preparations[1]["recent_style_choices"][0]["reference_id"] == "S02"
    assert preparations[1]["recent_style_choices"][0]["expression_action"] == "ACTUAL_ACTION_0"
    assert preparations[2]["recent_style_choices"][-1]["assistant_index"] == 1
    assert preparations[1]["recent_reply_shapes"][0]["opening"] == record.messages[1].content[:40]
    assert all(r["strategy"] == "source_choice_v2" for r in store.objects("character_delivery"))
    student = str([m.model_dump() for m in record.messages])
    assert "PREPARATION_ONLY_SENTINEL" not in student and "ACTUAL_ACTION_" not in student
    assert record.supervised_assistant_indices == [0, 1, 2]
    assert all(m.role in {"user", "assistant"} for m in record.messages)

    class Probe:
        def call(self, purpose, prompt, data, schema):
            assert purpose == "independent_review"
            assert "recent_style_choices" not in data
            assert "PREPARATION_ONLY_SENTINEL" not in str(data)
            assert "ACTUAL_ACTION_" not in str(data)
            raise RuntimeError("review input inspected")

    with pytest.raises(RuntimeError, match="review input inspected"):
        review_dialogue(store, Probe(), record)


def test_new_generation_does_not_relax_any_review_instruction(reciprocal_store):
    _, character = reciprocal_store
    old = character.model_copy(update={"delivery_strategy": "source_choice_v1",
                                       "conversation_strategy": None})
    assert instruction(character, "review") == instruction(old, "review")
    assert audit_instruction(character) == audit_instruction(old)
    assert RESPONSIVE_PLANNER in instruction(character, "plan")
    assert RESPONSIVE_PLANNER not in instruction(old, "plan")


def test_reciprocal_generation_still_rejects_generic_voice(reciprocal_store):
    store, character = reciprocal_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, ReciprocalTeacher(), plan, persona)
    reviewed = review_dialogue(store, GenericReviewTeacher(), record)
    assert not reviewed.reviews[-1].accepted
    assert store.get("turn_review", record.id)["voice_assessment"]["decision"] == "generic"


@pytest.mark.parametrize("styles,turn", [
    ([{"assistant_index": 1}], 1),
    ([{"assistant_index": 0}, {"assistant_index": 1}], 1),
    ([], 1),
])
def test_missing_or_future_style_receipts_fail_closed(styles, turn):
    with pytest.raises(ValueError, match="completed assistant prefix"):
        prior_style_choices(styles, {}, turn)


def test_style_history_keeps_inherited_prefix_without_rotating_sources():
    styles = [{"assistant_index": i, "attempt": 0, "evidence_id": "source",
               "expression_action": str(i)} for i in range(5)]
    result = prior_style_choices(styles, {"S02": {"id": "source"}}, 5)
    assert [r["assistant_index"] for r in result] == [1, 2, 3, 4]
    assert {r["reference_id"] for r in result} == {"S02"}
    with pytest.raises(ValueError, match="unavailable source"):
        prior_style_choices(styles, {}, 5)


def test_new_options_leave_historical_canonical_bytes_unchanged(tmp_path):
    _, config = voice_config(tmp_path)
    original = CharacterPack.model_validate(config["character"]).model_dump(mode="json")
    assert "conversation_strategy" not in original
    assert "delivery_strategy" not in original
    explicit = CharacterPack.model_validate({**original, "conversation_strategy": None,
                                             "delivery_strategy": None})
    assert digest(explicit.model_dump(mode="json")) == digest(original)


def test_resume_restores_actual_style_history_and_reuses_preparation(reciprocal_store):
    store, character = reciprocal_store
    plan = voice_plan(store, character).model_copy(update={"turns": 2})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class Backend:
        config = SimpleNamespace(model="fixture", reasoning_effort="low")

        def __init__(self):
            self.preparations = []
            self.interrupted = False

        def generate(self, prompt, schema):
            data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
            if "mode" in schema.model_fields:
                self.preparations.append(data)
                return schema.model_validate(dict(mode="personal", reference_ids=["S02"],
                    personal_stake="共同处理眼前的任务。", speaking_move="回应自己的分工。"))
            if "style_reference_id" in schema.model_fields:
                if len(data["messages"]) == 3 and not self.interrupted:
                    self.interrupted = True
                    raise RuntimeError("interrupted after second preparation")
                return reply(schema)
            return schema.model_validate(dict(content="我已经做好了一项。", conversation_finished=True))

    backend = Backend()
    teacher = Teacher(store, backend)
    teacher.optimization = OptimizationPolicy(early_checks=False, suffix_repair=False)
    with pytest.raises(RuntimeError, match="interrupted after second preparation"):
        generate_dialogue(store, teacher, plan, persona)
    assert len(store.objects("dialogue_checkpoint")) == 1
    record = generate_dialogue(store, teacher, plan, persona)
    assert len(backend.preparations) == 2
    assert backend.preparations[0]["recent_style_choices"] == []
    assert backend.preparations[1]["recent_style_choices"][0]["assistant_index"] == 0
    assert record.supervised_assistant_indices == [0, 1]
    assert len(store.objects("character_delivery")) == 2
