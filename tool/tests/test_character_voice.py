"""Source isolation and anti-rubber-stamp gates; synthetic text is not character evaluation."""
import copy

import pytest
import yaml
from test_character_pipeline import FixtureTeacher, fixture_config

from persona_data.loom.character import character_for, voice_dossier, voice_guidance
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.character_voice_preview import preview_plans, write_preview
from persona_data.loom.contracts import AgentContext, BehaviorPack, CharacterPack, PersonaSpec, ScenarioPlan
from persona_data.loom.generation import (
    VoiceAssessment,
    generate_dialogue,
    review_dialogue,
    style_references,
    voice_assessment_errors,
)
from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows


def voice_config(tmp_path):
    path, cfg = fixture_config(tmp_path)
    source = tmp_path / "amiya-train.txt"
    source.write_text(source.read_text() + '[name="阿米娅"] 这一组的事，我来负责。\n', encoding="utf-8")
    cfg["character"]["voice_facets"] = [{
        "id": "fixture-responsibility", "when": "分配任务", "guidance": "表达自己承担的任务。",
        "avoid": "只重复用户感受。", "limitations": "测试夹具，不能证明实际人物风格。",
        "anchors": [{"source_id": "train", "source_line": 2, "quote": "第0组需要先休息，再核查物资。"},
                    {"source_id": "train", "source_line": 5, "quote": "这一组的事，我来负责。"}]}]
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path, cfg


@pytest.fixture
def voice_store(tmp_path):
    path, cfg = voice_config(tmp_path)
    with Store(tmp_path / "workspace") as store:
        report = prepare_character(store, path)
        assert report["voice_facets"] == 1 and report["voice_anchor_count"] == 2
        yield store, character_for(store, character_id=cfg["character"]["id"])


def voice_plan(store, character):
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    primary = voice_dossier(store, character)[0]["anchors"][0]
    return ScenarioPlan(id="voice-fixture", split="train", category="reaction", family="分配任务",
        user_goal="安排剩下的事", opening="还有两项。", user_background="", emotional_cues="", development=[],
        ending="", turns=1, context=AgentContext(), evidence_ids=[primary["id"]], group_ids=primary["group_ids"],
        behavior_id=behavior.id, behavior_sha256=behavior.fingerprint, song_ids=[], run_fingerprint="fixture",
        input_policy="no_identity_v1", student_system_mode="empty", character_id=character.id)


def test_profile_expands_style_bank_but_never_student_input_or_fact_pool(voice_store):
    store, character = voice_store
    plan = voice_plan(store, character)
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    class DeliveryTeacher(FixtureTeacher):
        def call(self, purpose, instruction, data, schema):
            if purpose == "character_turn":
                assert list(schema.model_json_schema()["properties"])[:3] == [
                    "style_reference_id", "expression_action", "content"]
            return super().call(purpose, instruction, data, schema)
    teacher = DeliveryTeacher()
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, teacher, plan, persona)
    assert len(style_references(store, plan, behavior)) == 2
    _, _, data = teacher.calls[-1]
    assert len(data["voice_guidance"][0]["reference_ids"]) == 2
    assert [e["id"] for e in data["evidence"]] == plan.evidence_ids
    assert [m.role for m in record.messages] == ["user", "assistant"]
    assert "fixture-responsibility" not in str([m.model_dump() for m in record.messages])


@pytest.mark.parametrize("problem", ["validation", "test", "other_speaker", "wrong_quote", "future", "duplicate"])
def test_bad_voice_anchors_fail_closed(tmp_path, problem):
    path, cfg = voice_config(tmp_path)
    anchors = cfg["character"]["voice_facets"][0]["anchors"]
    if problem in {"validation", "test"}:
        anchors[0].update(source_id=problem, quote=f"第{1 if problem == 'validation' else 2}组需要先休息，再核查物资。")
    elif problem == "other_speaker":
        anchors[0].update(source_line=3, quote="这是其他人的回答。")
    elif problem == "wrong_quote":
        anchors[0]["quote"] = "这句话没有出处。"
    elif problem == "future":
        cfg["sources"][0]["known_at_chapter"] = 9
    else:
        anchors[1] = copy.deepcopy(anchors[0])
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with Store(tmp_path / "workspace") as store, pytest.raises(ValueError, match="Voice"):
        prepare_character(store, path)


class GenericReviewTeacher(FixtureTeacher):
    identity = {"model": "synthetic-fixture"}

    def call(self, purpose, instruction, data, schema):
        if purpose != "independent_review":
            return super().call(purpose, instruction, data, schema)
        reference = next(iter(data["style_references"]))
        turn = dict(factual_support=True, reaction_fit=True, body_style=True, continuity=True,
            customization=True, chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[],
            assistant_index=0, memory_consistency=True, history_used=[0], continuity_explanation="工程夹具。",
            style_comparison=dict(reference_id=reference, source_quote=data["style_references"][reference]["quote"],
                                  reply_quote=data["body_without_markers"][0], comparison="工程夹具。"))
        result = {"turns": [turn], "voice_assessment": {"decision": "generic", "relationship_fit": True,
                  "cues": [], "generic_patterns": ["通用核对建议"], "rationale": "逐轮合格不能证明人物感。"}}
        return schema.model_validate(result), "fixture-review", "fixture-prompt"


def test_generic_whole_dialogue_fails_despite_all_positive_turn_checks(voice_store):
    store, character = voice_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = GenericReviewTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    reviewed = review_dialogue(store, teacher, record)
    assert not reviewed.reviews[-1].accepted and not reviewed.reviews[-1].body_style
    assert store.get("turn_review", record.id)["voice_assessment"]["decision"] == "generic"


def test_positive_voice_assessment_needs_real_source_and_reply(voice_store):
    store, character = voice_store
    plan = voice_plan(store, character)
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    refs = style_references(store, plan, behavior)
    guidance = voice_guidance(store, character, refs)
    assessment = VoiceAssessment(decision="supported", relationship_fit=True, cues=[], generic_patterns=[], rationale="夹具")
    assert voice_assessment_errors(assessment, guidance, refs, ["具体回复。"], "reaction")
    data = assessment.model_dump()
    data["cues"] = [dict(assistant_index=0, facet_id=guidance[0]["id"], reference_id="S01",
                         reply_quote="不存在的回复", explanation="夹具")]
    assert voice_assessment_errors(VoiceAssessment.model_validate(data), guidance, refs, ["具体回复。"], "reaction")
    data["cues"][0]["reply_quote"] = "具体回复"
    assert not voice_assessment_errors(VoiceAssessment.model_validate(data), guidance, refs, ["具体回复。"], "reaction")


def test_preview_keeps_same_opening_and_cannot_admit_training(voice_store, tmp_path):
    store, character = voice_store
    plan = voice_plan(store, character)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    write_rows(baseline / "samples.jsonl", [dict(id="old", split="train", category="reaction",
        evidence=[store.get("evidence", plan.evidence_ids[0])], messages=[
            dict(role="user", content=plan.opening), dict(role="assistant", content="旧回复。"),
            dict(role="user", content="依赖旧回复的后续，不应被拿来接新回复。"), dict(role="assistant", content="旧后续。")])])
    write_json(baseline / "manifest.json", dict(kind="character_samples_v1", files={"samples.jsonl": file_hash(baseline / "samples.jsonl")}))
    teacher = GenericReviewTeacher()
    binding, plans = preview_plans(store, character.id, baseline, teacher.identity, limit=1)
    new_plan, _ = plans[0]
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = review_dialogue(store, teacher, generate_dialogue(store, teacher, new_plan, persona))
    result = write_preview(store, binding, plans, [record], tmp_path / "preview")
    pair = read_rows(tmp_path / "preview" / "pairs.jsonl")[0]
    assert pair["prompt"] == plan.opening and len(pair["history"]) == 1
    assert result["training_accepted"] is False and result["human_review_pending"] is True
    assert not store.objects("accepted") and not store.objects("character_sample_review")


def test_absent_voice_profile_preserves_previous_character_serialization(tmp_path):
    _, cfg = fixture_config(tmp_path)
    raw = cfg["character"]
    pack = CharacterPack.model_validate(raw)
    assert "voice_facets" not in pack.model_dump(mode="json")


def test_global_voice_feedback_reaches_repair_without_abandoned_future_details():
    from persona_data.loom.suffix_repair import causal_feedback

    feedback = [{"attempt": 0, "voice_failure": "generic", "failed_turns": [],
                 "rationale": "未出现的未来用户情节不得进入重写", "reasons": ["未发生的用户补充"]}]
    assert causal_feedback(feedback, 0) == [{"attempt": 0, "voice_failure": "generic"}]


def test_single_turn_feedback_cannot_be_used_for_multi_turn_regeneration(voice_store):
    store, character = voice_store
    plan = voice_plan(store, character).model_copy(update={"turns": 3})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    with pytest.raises(ValueError, match="single-turn"):
        generate_dialogue(store, FixtureTeacher(), plan, persona, 1, voice_feedback=[{"reasons": ["future"]}])
