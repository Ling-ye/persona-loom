"""Response obligations remain causal, teacher-only, and subordinate to review."""
import json
from types import SimpleNamespace

import pytest
import yaml
from test_character_delivery import reply
from test_character_voice import GenericReviewTeacher, voice_config, voice_plan
from test_loom_optimization import reject

from persona_data.loom.character import character_for
from persona_data.loom.character_data_review import audit_instruction
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.character_prompts import instruction
from persona_data.loom.contracts import OptimizationPolicy, PersonaSpec
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher
from persona_data.models import digest


@pytest.fixture
def response_store(tmp_path):
    path, config = voice_config(tmp_path)
    config["character"].update(delivery_strategy="source_choice_v3",
                               conversation_strategy="responsive_user_v1")
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with Store(tmp_path / "responsive") as store:
        prepare_character(store, path)
        yield store, character_for(store, character_id=config["character"]["id"])


def preparation(data):
    repairing = any(item.get("repair_this_reply") for item in data["previous_attempt_feedback"])
    return dict(mode="personal", reference_ids=["S02"], personal_stake="想共同处理眼前的事情。",
                speaking_move="承接眼前的分工。",
                response_obligations=[dict(user_quote=data["messages"][-1]["content"][:30],
                    handling="present_response", instruction="RESPONSE_PREPARATION_ONLY")],
                repair_diagnosis="REPAIR_DIAGNOSIS_ONLY" if repairing else "")


class ResponseTeacher:
    optimization = OptimizationPolicy(early_checks=False)

    def __init__(self, mutation=None):
        self.calls = []
        self.mutation = mutation

    def call(self, purpose, prompt, data, schema):
        self.calls.append((purpose, prompt, data))
        assert "FUTURE_SECRET" not in json.dumps(data, ensure_ascii=False)
        if purpose == "character_delivery_v3":
            value = preparation(data)
            if self.mutation:
                self.mutation(value)
            result = schema.model_validate(value)
        elif purpose == "character_turn":
            assert data["delivery_choice"]["response_obligations"]
            result = reply(schema)
            result.content += f" 第{data['attempt']}版。"
        elif purpose == "user_turn":
            result = schema.model_validate(dict(content="我已经完成眼前这一项了。",
                                                conversation_finished=data["dialogue_phase"] == "closing"))
        else:
            raise AssertionError(purpose)
        return result, digest([purpose, data]), "fixture-prompt"


def test_obligations_bind_actual_user_and_never_reach_student_or_reviewer(response_store):
    store, character = response_store
    plan = voice_plan(store, character).model_copy(update={"turns": 2, "ending": "UNSEEN_ENDING"})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = ResponseTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    for purpose, _, data in teacher.calls:
        if purpose != "user_turn":
            assert "UNSEEN_ENDING" not in str(data)
    receipts = store.objects("character_delivery")
    assert len(receipts) == 2
    assert all(r["strategy"] == "source_choice_v3" and not r["canonical_fact"]
               and not r["review_decision"] for r in receipts)
    assert record.supervised_assistant_indices == [0, 1]
    assert all(m.role in ("user", "assistant") for m in record.messages)
    assert "PREPARATION_ONLY" not in str(record.messages)

    class Probe:
        def call(self, purpose, prompt, data, schema):
            assert purpose == "independent_review"
            assert "delivery_choice" not in data and "PREPARATION_ONLY" not in str(data)
            assert "response_obligations" not in str(data) and "repair_diagnosis" not in str(data)
            raise RuntimeError("review input inspected")

    with pytest.raises(RuntimeError, match="review input inspected"):
        review_dialogue(store, Probe(), record)


def test_repair_diagnosis_sees_current_failed_reply_and_no_abandoned_future(response_store):
    store, character = response_store
    plan = voice_plan(store, character).model_copy(update={"turns": 3})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    original = generate_dialogue(store, ResponseTeacher(), plan, persona)
    reject(store, original, bad=1)
    teacher = ResponseTeacher()
    revised = generate_dialogue(store, teacher, plan, persona, attempt=1)
    assert revised.messages[:3] == original.messages[:3]
    preparations = [data for purpose, _, data in teacher.calls if purpose == "character_delivery_v3"]
    assert len(preparations) == 2
    repair = next(d for d in preparations[0]["previous_attempt_feedback"] if d.get("repair_this_reply"))
    assert repair["rejected_reply"] == original.messages[3].content
    assert preparations[0]["messages"] == [m.model_dump() for m in original.messages[:3]]
    assert not any(d.get("repair_this_reply") for d in preparations[1]["previous_attempt_feedback"])
    assert store.get("suffix_repair", revised.id)["preserved_assistant_turns"] == 1
    assert revised.supervised_assistant_indices == [0, 1, 2]
    assert revised.lineage[-1].operation == "repair"
    assert not store.objects("accepted")


@pytest.mark.parametrize("mutation", [
    lambda value: value["response_obligations"][0].update(user_quote="not in the current user message"),
    lambda value: value.update(response_obligations=[]),
    lambda value: value.update(repair_diagnosis="Invented repair diagnosis without a rejected reply"),
])
def test_invalid_obligation_or_unbound_diagnosis_does_not_reach_actor(response_store, mutation):
    store, character = response_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = ResponseTeacher(mutation)
    with pytest.raises(ValueError):
        generate_dialogue(store, teacher, plan, persona)
    assert [purpose for purpose, _, _ in teacher.calls] == ["character_delivery_v3"]
    assert not store.objects("character_delivery") and not store.objects("generated")


def test_actual_repair_requires_diagnosis(response_store):
    store, character = response_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    original = generate_dialogue(store, ResponseTeacher(), plan, persona)
    reject(store, original, bad=0)
    teacher = ResponseTeacher(lambda value: value.update(repair_diagnosis=""))
    with pytest.raises(ValueError, match="requires_current_rejected_reply"):
        generate_dialogue(store, teacher, plan, persona, attempt=1)
    assert all(purpose != "character_turn" for purpose, _, _ in teacher.calls)


def test_review_rules_unchanged_and_generic_still_rejected(response_store):
    store, character = response_store
    old = character.model_copy(update={"delivery_strategy": "source_choice_v2"})
    assert instruction(old, "review") == instruction(character, "review")
    assert audit_instruction(old) == audit_instruction(character)
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, ResponseTeacher(), plan, persona)
    reviewed = review_dialogue(store, GenericReviewTeacher(), record)
    assert not reviewed.reviews[-1].accepted


def test_preparation_cached_across_actor_interruption(response_store):
    store, character = response_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))

    class Backend:
        config = SimpleNamespace(model="fixture", reasoning_effort="low")
        preparations = 0
        actors = 0

        def generate(self, prompt, schema):
            data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
            if "response_obligations" in schema.model_fields:
                self.preparations += 1
                return schema.model_validate(preparation(data))
            self.actors += 1
            if self.actors == 1:
                raise RuntimeError("interrupted actor")
            return reply(schema)

    backend = Backend()
    with pytest.raises(RuntimeError, match="interrupted actor"):
        generate_dialogue(store, Teacher(store, backend), plan, persona)
    record = generate_dialogue(store, Teacher(store, backend), plan, persona)
    assert backend.preparations == 1 and backend.actors == 2
    assert len(store.objects("character_delivery")) == 1
    assert record.supervised_assistant_indices == [0]
