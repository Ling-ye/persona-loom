"""Secondary findings must reach retries, with no future dialogue disclosure."""
from copy import deepcopy

import pytest

from persona_data.models import digest
from persona_data.loom.review_feedback import effective_turn_review
from persona_data.loom.character import mixed_address_errors
from test_character_voice import voice_store as voice_store, voice_plan
from test_character_pipeline import FixtureTeacher


@pytest.mark.parametrize("reply", ["谢谢你！如果您愿意，我想收下。", "您先坐，我来替你看看。"])
def test_mixed_direct_singular_address_is_detected(reply):
    assert mixed_address_errors(reply)


@pytest.mark.parametrize("reply", [
    "他说“谢谢你”，博士，您听见了吗？", "你们慢慢来，博士，您先坐。", "你好，您是来访者吧？"])
def test_quotes_groups_and_greetings_are_not_singular_mixtures(reply):
    assert not mixed_address_errors(reply)


def test_secondary_failure_is_merged_without_mutating_primary():
    from types import SimpleNamespace
    turn = dict(assistant_index=0, factual_support=True, reaction_fit=True, body_style=True,
                continuity=True, customization=True, chinese_naturalness=True, responsive=True,
                memory_consistency=True, reasons=[], unsupported_claims=[])
    record={"messages":[{"role":"user","content":"current"}],"plan":{"id":"plan"},"reviews":["primary"]}
    second={**record,"reviews":["secondary"]}
    primary={"turns":[deepcopy(turn)]}
    secondary={"record_sha256":digest({**second,"reviews":[]}),
               "turns":[{**turn,"customization":False,"reasons":["second-only failure"]}]}
    receipt={"record_id":"record","record_sha256":digest(record),
             "second_review":{"record_id":"second","sha256":digest(second)}}
    values={("turn_review","record"):primary,("turn_review","second"):secondary,
            ("reviewed","record"):record,("reviewed","second"):second}
    store=SimpleNamespace(get=lambda k,i:values[(k,i)],objects=lambda k:[receipt])
    merged=effective_turn_review(store,"record")
    assert not merged["turns"][0]["customization"]
    assert primary["turns"][0]["customization"]
    assert merged["secondary_review_sources"][0]["record_id"]=="second"
    values[("reviewed","second")]={**second,"messages":[{"role":"user","content":"changed"}]}
    with pytest.raises(RuntimeError,match="binding"):
        effective_turn_review(store,"record")


def test_address_error_stops_before_following_user_call(voice_store,monkeypatch):
    from persona_data.loom.contracts import OptimizationPolicy,PersonaSpec
    from persona_data.loom.generation import generate_dialogue
    from persona_data.loom.suffix_repair import EarlyCheckError
    store,character=voice_store
    assert "address_consistency" not in character.model_dump()
    character=character.model_copy(update={"address_consistency":"single_interlocutor_zh_v1"})
    from persona_data.loom import generation
    monkeypatch.setattr(generation,"character_for",lambda *a,**k:character)
    plan=voice_plan(store,character).model_copy(update={"turns":2,"development":["FUTURE_SENTINEL"]})
    persona=PersonaSpec.model_validate(store.get("persona",character.persona_id))
    class BrokenAddress(FixtureTeacher):
        optimization=OptimizationPolicy()
        def call(self,purpose,instruction,data,schema):
            response,call,prompt=super().call(purpose,instruction,data,schema)
            if hasattr(response,"content") and purpose!="user_turn":
                response=response.model_copy(update={"content":"博士，谢谢你，您辛苦了。"})
            return response,call,prompt
    teacher=BrokenAddress()
    with pytest.raises(EarlyCheckError,match="mixed_direct_address"):
        generate_dialogue(store,teacher,plan,persona)
    assert not any(p=="user_turn" for p,_,_ in teacher.calls)


def test_fact_repair_hints_do_not_expose_review_prose_or_future():
    from persona_data.loom.suffix_repair import causal_feedback
    proof = {"first_failed_assistant_index": 1, "failed_dimensions": ["factual_support"],
             "rejected_reply_at_repair_point": "旧事实被误用于当前材料。"}
    feedback = [{"attempt": 0, "failed_turns": [
        {"assistant_index": 1, "failed_dimensions": ["factual_support"], "reasons": ["REVIEWER_SECRET"]},
        {"assistant_index": 2, "failed_dimensions": ["memory_consistency"], "reasons": ["FUTURE_SECRET"]}]}]
    before = causal_feedback(feedback, 0, proof)
    assert before == []
    at = causal_feedback(feedback, 1, proof)
    assert at[-1]["fact_repair_checks"]
    assert at[-1]["rejected_reply"] == proof["rejected_reply_at_repair_point"]
    assert "REVIEWER_SECRET" not in str(at) and "FUTURE_SECRET" not in str(at)
    assert not any(x.get("assistant_index", 0) > 1 for x in at[0]["failed_turns"])
    proof["failed_dimensions"] = ["body_style"]
    assert "fact_repair_checks" not in causal_feedback(feedback, 1, proof)[-1]
