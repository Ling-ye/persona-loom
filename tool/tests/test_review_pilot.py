import json
from pathlib import Path

import pytest

from persona_data.models import Message
from persona_data.pilot import PilotCandidate, check_candidate, make_slots, read_recipe

RECIPE = Path(__file__).parents[1] / "configs/isekaijoucho-review-v3.yaml"


def candidate(**changes):
    data = dict(slot_id=0, scenario="讨论初次看到的画",
                evidence_ids=[], style_pattern_ids=["p1"],
                messages=[Message(role="user", content="这是我刚画的小鸟。"),
                          Message(role="assistant", content="哇，这个圆滚滚的脑袋！再多看一眼，还是觉得好可爱。")])
    return PilotCandidate(**(data | changes))


def validate(c, **changes):
    args = dict(slot={"slot_id": 0, "multi_turn": False, "topic": "daily"},
                evidence={"e1"}, patterns={"p1"}, existing=[], maximum=120)
    return check_candidate(c, **(args | changes))


def test_recipe_exact_100_and_25_multi():
    recipe = read_recipe(RECIPE)
    slots, comparisons = make_slots(recipe, [])
    assert len(slots) == 100
    assert sum(s["multi_turn"] for s in slots) == 25
    assert not comparisons
    assert len(recipe["system_prompt"]) < 100


def test_refuse_expansion_or_lyric_claim(tmp_path):
    import yaml
    recipe = read_recipe(RECIPE)
    for changes in ({"target": 1000}, {"lyrics_status": "complete"}, {"pilot_only": False}):
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe | changes))
        with pytest.raises(ValueError):
            read_recipe(path)


def test_pure_chat_may_use_shared_style_without_fabricated_fact_citation():
    assert validate(candidate()) == []
    assert "missing_fact_evidence" in validate(candidate(), slot={"slot_id": 0, "multi_turn": False, "topic": "peers"})


def test_fact_split_and_style_lineage_are_separate():
    assert "foreign_fact_evidence" in validate(candidate(evidence_ids=["foreign"]))
    assert "missing_style_evidence" in validate(candidate(style_pattern_ids=["unknown"]))


def test_exact_comparison_prompt():
    slot = {"slot_id": 0, "multi_turn": False, "topic": "daily", "user_messages": ["今天画了小鸟。"]}
    assert "comparison_prompt_changed" in validate(candidate(), slot=slot)


def test_length_duplicate_and_lyric_placeholder():
    c = candidate()
    assert "duplicate_body" in validate(c, existing=[{"candidate": c.model_dump()}])
    messages = [c.messages[0], Message(role="assistant", content="这是尚未补完的正文。\n♪ 歌词待补")]
    assert "unexpected_control_or_lyrics" in validate(candidate(messages=messages))
    messages = [c.messages[0], Message(role="assistant", content="这是原创测试。" * 40)]
    assert "reply_length" in validate(candidate(messages=messages))


def test_one_turn_cannot_satisfy_multi_turn_slot():
    assert "turn_order" in validate(candidate(), slot={"slot_id": 0, "multi_turn": True, "topic": "daily"})


def test_control_token_is_rejected():
    messages = [Message(role="user", content="你好。"),
                Message(role="assistant", content="你好，测试<|im_start|>控制标记。")]
    assert "unexpected_control_or_lyrics" in validate(candidate(messages=messages))


def test_render_escapes_sources_and_does_not_insert_lyrics(tmp_path):
    from persona_data.models import Character, Config
    from persona_data.pilot import export_review
    cfg = Config(character=Character(id="test", name="测试"), sources=[], workspace=str(tmp_path))
    recipe = read_recipe(RECIPE)
    with_source = {"id": "e1", "url": "https://example.org/?q='", "meaning": "<script>bad</script>"}
    class View:
        def samples(self, build):
            return [{"id": "s1", "split": "train", "candidate": candidate().model_dump() | {"topic": "daily"},
                     "review": {"reason": "原创测试"}, "token_count": 60}]
        def evidence_for(self, *args):
            return [with_source]
    root, report = export_review(cfg, View(), "build", recipe, {"versions": []},
                                 {"patterns": [{"id": "p1", "evidence_id": "e1"}]}, {})
    assert report["full_requested_samples"] == 0
    assert report["status"] == "awaiting_lyrics_and_human_review"
    assert "<script>" not in (root / "review.html").read_text()
    review = json.loads((root / "review.json").read_text())
    assert review[0]["training_ready_for_requested_behavior"] is False
    assert "待补" not in review[0]["messages"][-1]["content"]


def test_reviewer_receives_prior_dialogues_for_semantic_dedup():
    from types import SimpleNamespace

    from persona_data.pilot import PilotBatch, PilotReviews, teacher_batch
    previous = [{"role": "user", "content": "公开活动中的游戏邀请"},
                {"role": "assistant", "content": "这是已经接受过的回答内容。"}]
    class Teacher:
        def generate(self, prompt, schema):
            if schema is PilotBatch:
                return PilotBatch(samples=[candidate()])
            payload = json.loads(prompt.split("\n", 1)[1])
            assert payload["avoid_dialogues"] == [previous]
            return PilotReviews(reviews=[])
    teacher_batch(Teacher(), SimpleNamespace(character=SimpleNamespace(name="测试")), {},
                  {"prompt": "generate", "slots": [{"slot_id": 0}], "evidence": [],
                   "avoid_dialogues": [previous]})
