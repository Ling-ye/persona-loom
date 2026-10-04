from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from persona_data.lyric_expand import (ExpansionCandidate, duplicate_errors, make_expansion_slots,
                                      read_expansion_recipe, render_candidate, verify_approved)
from persona_data.models import AdapterError

RECIPE = Path(__file__).parents[1] / "configs/isekaijoucho-expand-v5.yaml"


def fixtures():
    recipe = read_expansion_recipe(RECIPE)
    line = {"id": "line", "split": "train", "text": "これは利用者が用意した架空の歌詞", "text_key": "line-hash",
            "version_id": "song", "title": "原创测试歌", "url": "https://example.org/lyric",
            "line_number": 1, "start": 0, "end": 20}
    profile = {"patterns": [{"id": "p1", "evidence_id": "style"}], "evidence_ids": ["style"]}
    slot = {"number": 101, "slot_id": 101, "multi_turn": False, "split": "train", "topic": "daily"}
    c = ExpansionCandidate(number=101, scenario="原创测试场景", evidence_ids=[], style_pattern_ids=["p1"],
                           user_messages=["我完成了自己设计的测试图案。"],
                           replies=[{"body": "哇，这个图案是你自己设计的吗，好厉害！", "line_id": "line", "connection": "原创测试联系"}])
    return recipe, line, profile, slot, c


def test_expansion_is_exactly_100_and_25_multi_with_fixed_split():
    recipe = read_expansion_recipe(RECIPE)
    slots = make_expansion_slots(recipe)
    assert [s["number"] for s in slots] == list(range(101, 201))
    assert Counter(s["split"] for s in slots) == {"train": 80, "validation": 10, "test": 10}
    assert sum(s["multi_turn"] for s in slots) == 25
    assert Counter(s["topic"] for s in slots) == {"daily": 50, "works": 20, "peers": 20, "updates": 5, "uncertainty": 5}


def test_unapproved_scale_or_missing_split_is_rejected(tmp_path):
    original = yaml.safe_load(RECIPE.read_text())
    for change in ({"target": 1000}, {"additional": 900}, {"approved_count": 0},
                   {"split_topics": {"train": {"daily": 100}}}):
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(original | change))
        with pytest.raises(ValueError):
            read_expansion_recipe(path)


def test_assembled_suffix_is_exact_and_usage_includes_existing_samples():
    recipe, line, profile, slot, c = fixtures()
    messages, refs, styles, errors = render_candidate(c, slot, recipe, {"line": line}, {}, profile, Counter())
    assert not errors
    assert messages[-1]["content"].endswith("\n♪ " + line["text"])
    assert styles == ["style"]
    assert refs[0]["id"] == "line"
    assert "lyric_overused" in render_candidate(c, slot, recipe, {"line": line}, {}, profile, Counter({"line-hash": 5}))[-1]
    assert "foreign_or_cross_split_lyric" in render_candidate(
        c, slot | {"split": "test"}, recipe, {"line": line}, {}, profile, Counter())[-1]


def test_facts_and_all_assistant_turns_must_be_grounded():
    recipe, line, profile, slot, c = fixtures()
    bad = c.model_copy(update={"evidence_ids": ["other-split"]})
    assert "foreign_fact_evidence" in render_candidate(bad, slot, recipe, {"line": line}, {}, profile, Counter())[-1]
    errors = render_candidate(c, slot | {"multi_turn": True}, recipe, {"line": line}, {}, profile, Counter())[-1]
    assert "wrong_turn_count" in errors
    assert "missing_fact_evidence" in render_candidate(c, slot | {"topic": "peers"}, recipe, {"line": line}, {}, profile, Counter())[-1]


def test_heldout_and_approved_dialogues_are_excluded():
    _, _, _, _, c = fixtures()
    existing = [{"candidate": {"messages": [{"role": "user", "content": c.user_messages[0]}],
                               "replies": [r.model_dump() for r in c.replies]}}]
    assert set(duplicate_errors(c, existing, c.user_messages)) == {
        "duplicate_user_scenario", "duplicate_body", "heldout_prompt_overlap"}
    assert not duplicate_errors(c, [], ["昨晚我在公园遇见了三只流浪猫。"])


def test_approved_validation_rejects_disabled_and_changed_sources():
    recipe, line, profile, _, _ = fixtures()
    # Fail on source selection before attempting to accept any synthetic rows.
    rows = [{"candidate": {"number": n}} for n in range(1, 101)]
    snapshot = {"base_snapshot": {"versions": ["fact"], "splits": {"fact": "train"}},
                "lyric_versions": ["song"], "lyric_splits": {"song": "train"}, "lyric_clusters": {"song": "group"}}
    library = {"splits": {"song": "train"}, "clusters": {"song": "group"}, "lines": [line]}
    with pytest.raises(AdapterError, match="disabled or missing"):
        verify_approved(rows, library, recipe, snapshot, {"song"}, profile, {})
    with pytest.raises(AdapterError, match="whole-song"):
        verify_approved(rows, library | {"splits": {"song": "test"}}, recipe, snapshot, {"song", "fact"}, profile, {})
    with pytest.raises(AdapterError, match="training sources only"):
        verify_approved(rows, library, recipe, snapshot, {"song", "fact"}, profile,
                        {"style": {"version_id": "validation-fact"}})


def test_compact_teacher_aliases_restore_full_lineage_without_mutating_plan():
    import json
    from types import SimpleNamespace
    from persona_data.lyric_expand import ExpansionBatch, compact_teacher_input, generate_expansion
    from persona_data.pilot import PilotReviews
    recipe, line, profile, slot, c = fixtures()
    profile["rules"] = ["原创测试规则"]
    fact = {"id": "full-fact-id", "quote": "原创事实", "meaning": "原创测试事实", "speaker": "测试角色", "attribution": "first_person"}
    plan = {"slots": [slot], "lyric_pool": [line], "fact_evidence": [fact], "heldout_prompts": [],
            "avoid_dialogues": [[{"role": "system", "content": "旧系统"}, {"role": "assistant", "content": "旧正文\n♪ 旧唱词"}]]}
    original = deepcopy(plan)
    _, view, lines, facts = compact_teacher_input(profile, plan)
    assert view["lyric_pool"] == [{"id": "L001", "title": line["title"], "text": line["text"]}]
    assert view["avoid_dialogues"] == [[{"role": "assistant", "content": "旧正文"}]]
    assert lines == {"L001": "line"} and facts == {"E001": "full-fact-id"}
    class Teacher:
        def generate(self, prompt, schema):
            data = json.loads(prompt.split("\n", 1)[1])
            if schema is ExpansionBatch:
                assert data["lyric_pool"][0]["id"] == "L001"
                candidate = c.model_copy(update={"evidence_ids": ["E001"], "replies": [c.replies[0].model_copy(update={"line_id": "L001"})]})
                return ExpansionBatch(samples=[candidate])
            assert data["candidates"][0]["evidence_ids"] == ["E001"]
            assert data["candidates"][0]["messages"][-1]["content"].endswith(line["text"])
            return PilotReviews(reviews=[])
    candidates, _ = generate_expansion(Teacher(), SimpleNamespace(character=SimpleNamespace(name="原创")), recipe, profile, plan)
    assert candidates[0].replies[0].line_id == "line"
    assert candidates[0].evidence_ids == ["full-fact-id"]
    assert plan == original
