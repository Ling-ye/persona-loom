"""Required reply terms are per-turn output constraints, never student prompts or persona proof."""
import copy
import json

import pytest
import yaml
from test_character_pipeline import FixtureTeacher, fixture_config, freeze_fixture
from test_character_scoring import FixtureJudge, actual_fixture
from test_character_voice import GenericReviewTeacher, voice_config, voice_plan

from persona_data.loom.character import character_for, full_role_card, teacher_context
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.character_prompts import instruction
from persona_data.loom.character_scoring import score_run
from persona_data.loom.character_voice_preview import preview_plans, write_preview
from persona_data.loom.contracts import BehaviorPack, CharacterPack, PersonaSpec
from persona_data.loom.generation import deterministic_checks, generate_dialogue, review_dialogue
from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
from persona_data.models import digest


@pytest.fixture
def required_store(tmp_path):
    path, cfg = voice_config(tmp_path)
    cfg["character"]["required_reply_terms"] = ["博士"]
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with Store(tmp_path / "workspace") as store:
        assert prepare_character(store, path)["ready"]
        yield store, character_for(store, character_id=cfg["character"]["id"])


def test_terms_reach_teacher_and_prompt_baseline_but_not_student_inputs(required_store):
    store, character = required_store
    plan = voice_plan(store, character).model_copy(update={"turns": 2})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = FixtureTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    assert all("每条 assistant 回复的实际正文必须包含‘博士’" in prompt
               for purpose, prompt, _ in teacher.calls if purpose == "character_turn")
    assert "每条 assistant 回复的实际正文必须包含‘博士’" in full_role_card(store, character)
    assert "无需每轮报姓名或称呼对方" not in instruction(character, "actor")
    assert "缺少则 customization=false" in instruction(character, "review")
    assert "不能叫错身份" in teacher_context(character)
    assert [m.role for m in record.messages] == ["user", "assistant", "user", "assistant"]
    assert not any("逐条回复硬性要求" in m.content for m in record.messages)


def test_every_reply_is_checked_without_credit_from_users_annotations_or_other_turns(required_store):
    store, character = required_store
    plan = voice_plan(store, character).model_copy(update={"turns": 2})
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, FixtureTeacher(), plan, persona)
    record.messages[1].content = "博士，" + record.messages[1].content
    record.messages[2].content = "博士是我的同事。我更正一下，只有两项。"
    record.annotations[1].traits = ["博士"]
    assert deterministic_checks(record, behavior, store) == ["turn:1:required_reply_term_missing:博士"]
    record.messages[3].content += "博士。"
    assert not deterministic_checks(record, behavior, store)
    record.messages[1].content = "先核对两项。"
    record.supervised_assistant_indices = [1]
    assert deterministic_checks(record, behavior, store) == ["turn:0:required_reply_term_missing:博士"]


def test_missing_terms_do_not_change_legacy_canonical_bytes(tmp_path):
    _, cfg = fixture_config(tmp_path)
    pack = CharacterPack.model_validate(cfg["character"])
    canonical = pack.model_dump(mode="json")
    assert "required_reply_terms" not in canonical
    assert CharacterPack.model_validate({**canonical, "required_reply_terms": []}).fingerprint == digest(canonical)
    assert "逐条回复硬性要求" not in teacher_context(pack)
    assert "没有逐轮固定称呼要求" in teacher_context(pack)


def test_unrelated_character_does_not_inherit_doctor_relationship(tmp_path):
    _, cfg = fixture_config(tmp_path)
    pack = CharacterPack.model_validate(cfg["character"]).model_copy(update={
        "name": "ヰ世界情緒", "world": "公开艺术活动", "canon_cutoff": "已确认访谈",
        "default_interlocutor": "新认识的聊天对象", "expression_rules": ["仅参考本人访谈表达"],
        "boundaries": ["不编造既有共同经历"], "required_reply_terms": [],
    })
    for kind in ("plan", "actor", "review"):
        prompt = instruction(pack, kind)
        assert "ヰ世界情緒" in prompt
        assert "新认识的聊天对象" in prompt
        assert "博士" not in prompt
        assert "感染者" not in prompt
    configured = pack.model_copy(update={"default_interlocutor": "博士", "required_reply_terms": ["博士"]})
    assert "每条 assistant 回复的实际正文必须包含‘博士’" in instruction(configured, "actor")


@pytest.mark.parametrize("terms", [[""], [" "], [" 博士"], ["博士 "], ["博士", "博士"]])
def test_invalid_required_terms_are_rejected(tmp_path, terms):
    _, cfg = fixture_config(tmp_path)
    with pytest.raises(ValueError, match="Required reply terms"):
        CharacterPack.model_validate({**cfg["character"], "required_reply_terms": terms})


def test_actual_scoring_counts_missing_terms_independently_of_judge(required_store, tmp_path):
    store, character = required_store
    suite = freeze_fixture(store, {"character": {"id": character.id}}, tmp_path) / "heldout"
    run = actual_fixture(tmp_path / "run", suite, section="regression")
    report = score_run(store, FixtureJudge(store), suite, run, tmp_path / "scores", section="regression")
    assert report["required_reply_terms"] == ["博士"]
    assert report["metrics"]["required_reply_terms"]["rate"] == 0
    assert report["metrics"]["required_reply_terms"]["total"] == report["metrics"]["turns"]
    assert all(row["missing_reply_terms"] == ["博士"] for row in read_rows(tmp_path / "scores/turn-scores.jsonl"))


def test_preview_shows_required_term_by_default_and_keeps_masked_style_view(required_store, tmp_path):
    store, character = required_store
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    source_plan = voice_plan(store, character)
    write_rows(baseline / "samples.jsonl", [dict(id="old", split="train", category="reaction",
        evidence=[store.get("evidence", source_plan.evidence_ids[0])], messages=[
            dict(role="user", content=source_plan.opening), dict(role="assistant", content="旧回复。")])])
    write_json(baseline / "manifest.json", dict(kind="character_samples_v1",
        files={"samples.jsonl": file_hash(baseline / "samples.jsonl")}))
    teacher = GenericReviewTeacher()
    binding, plans = preview_plans(store, character.id, baseline, teacher.identity, limit=1)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, teacher, plans[0][0], persona)
    missing = copy.deepcopy(record)
    with pytest.raises(ValueError, match="violates required reply terms"):
        write_preview(store, binding, plans, [missing], tmp_path / "bad-preview")
    assert not (tmp_path / "bad-preview").exists()
    record.messages[1].content = "博士，" + record.messages[1].content
    reviewed = review_dialogue(store, teacher, record)
    result = write_preview(store, binding, plans, [reviewed], tmp_path / "preview")
    pair = read_rows(tmp_path / "preview/pairs.jsonl")[0]
    assert "博士" in pair["B"] and "博士" not in pair["masked_B"]
    assert binding["required_reply_terms"] == ["博士"]
    html = (tmp_path / "preview/review.html").read_text(encoding="utf-8")
    embedded = json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert embedded["sections"][0]["rows"][0]["B"] == pair["B"]
    assert "默认显示完整回复" in embedded["sections"][0]["instructions"]
    assert not result["training_accepted"] and not reviewed.reviews[-1].accepted
    assert not store.objects("accepted") and not store.objects("character_sample_review")
