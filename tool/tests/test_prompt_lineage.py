from persona_data.build import choose_evidence, generation_prompt, review_prompt
from persona_data.models import Character, Config


def test_shared_profile_does_not_expose_foreign_citation_ids():
    config = Config(character=Character(id="star", name="星灯"), sources=[])
    profile = {"style_guide": ["自然回应"], "evidence_ids": ["TRAIN_ONLY_PROFILE_ID"], "uncertainty_notes": []}
    evidence = [{"id": "HELD_OUT_EVIDENCE_ID", "kind": "style", "quote": "原创测试"}]
    prompt = generation_prompt(config, profile, evidence, [], "test", 0, 10)
    assert "TRAIN_ONLY_PROFILE_ID" not in prompt
    assert "HELD_OUT_EVIDENCE_ID" in prompt
    assert "ヰ世界情緒" not in prompt
    assert "ヰ世界情緒" not in review_prompt(config, profile, evidence, [])
    assert "TRAIN_ONLY_PROFILE_ID" not in review_prompt(config, profile, evidence, [])


def test_daily_batches_have_style_evidence_when_available():
    pool = [{"id": str(i), "version_id": str(i), "kind": "facts"} for i in range(90)]
    pool += [{"id": "style" + str(i), "version_id": "interview", "kind": "style"} for i in range(6)]
    result = choose_evidence(pool, 42, "build", "train", 0)
    assert len(result) == 16
    assert len({e["id"] for e in result}) == 16
    assert sum(e["kind"] == "style" for e in result) >= 4
    assert result == choose_evidence(pool, 42, "build", "train", 0)
