import pytest

from persona_data.lyric_revision import apply_prompt_overrides, compatible_snapshot, reusable_candidate
from persona_data.models import AdapterError


def row(number=35):
    return {"number": number, "topic":"daily", "old_version":None,
            "fact_evidence_ids":[], "shared_style_evidence_ids":["style"],
            "messages":[{"role":"system","content":"角色"},
                        {"role":"user","content":"旧的重复问题"},
                        {"role":"assistant","content":"原来的回答"}]}


def test_override_retains_original_and_only_changes_requested_user():
    original = row()
    changed = apply_prompt_overrides([original], {35:["新的独立问题"]})[0]
    assert original["messages"][1]["content"] == "旧的重复问题"
    assert changed["messages"][1]["content"] == "新的独立问题"
    assert changed["original_body_messages"] == original["messages"]
    assert not reusable_candidate(original, changed)
    assert reusable_candidate(original, original)


def test_override_cannot_change_comparisons_facts_or_turn_count():
    for change in ({"old_version":{"sample_id":"old"}},{"topic":"works"},{"fact_evidence_ids":["fact"]}):
        with pytest.raises(AdapterError):
            apply_prompt_overrides([row() | change], {35:["新的问题"]})
    with pytest.raises(AdapterError):
        apply_prompt_overrides([row()], {35:["多出的问题","另一个问题"]})


def test_reuse_rejects_changed_sources_model_lyrics_and_system():
    old = {"sources":["enabled-source"],"model":"model","lyric_splits":{"v":"train"},
           "recipe":{"target":100,"system_prompt":"角色","lyrics":{"required":True},"max_body_chars":120}}
    new = old | {"recipe": old["recipe"] | {"replace_user_prompts":{35:["新问题"]}}}
    assert compatible_snapshot(old,new)
    for change in ({"sources":[]},{"model":"different"},{"lyric_splits":{"v":"test"}}):
        assert not compatible_snapshot(old,new | change)
    assert not compatible_snapshot(old,new | {"recipe":new["recipe"] | {"system_prompt":"另一个角色"}})
