import json

from persona_data.build import reviewed_batches
from persona_data.models import CandidateBatch, Character, Config, ReviewBatch


def test_missing_review_is_repaired_without_retrying_quality_rejection():
    cfg = Config(character=Character(id="star", name="星灯"), sources=[])
    class Teacher:
        calls = 0
        def generate(self, prompt, schema):
            if schema is CandidateBatch:
                return CandidateBatch.model_validate({"samples": [{
                    "category": "daily", "scenario": str(i), "evidence_ids": ["e1"],
                    "messages": [{"role": "user", "content": str(i)},
                                 {"role": "assistant", "content": "原创中文测试回答。"}]
                } for i in range(2)]})
            assert schema is ReviewBatch
            self.calls += 1
            payload = json.loads(prompt[prompt.index('{"character"'):])
            if self.calls == 2:
                assert len(payload["candidates"]) == 1
                assert payload["candidates"][0]["scenario"] == "1"
            return ReviewBatch.model_validate({"reviews": [{
                "index": 0, "accepted": self.calls == 2, "grounding": 5 if self.calls == 2 else 2,
                "naturalness": 5, "style": 5, "reason": "fixture"}]})
    teacher = Teacher()
    result = list(reviewed_batches(cfg, {}, teacher, [{"prompt":"generate","evidence":[],"count":2}]))[0]
    assert result[2] is None
    assert not result[1][1][0].accepted
    assert result[1][1][1].accepted
    assert teacher.calls == 2



def test_conflicting_duplicate_review_keeps_rejection():
    cfg = Config(character=Character(id="star", name="星灯"), sources=[])
    class Teacher:
        calls = 0
        def generate(self, prompt, schema):
            if schema is CandidateBatch:
                return CandidateBatch.model_validate({"samples": [{
                    "category": "daily", "scenario": "fixture", "evidence_ids": ["e1"],
                    "messages": [{"role": "user", "content": "原创问题"},
                                 {"role": "assistant", "content": "原创中文测试回答。"}]}]})
            self.calls += 1
            assert self.calls == 1
            return ReviewBatch.model_validate({"reviews": [
                {"index": 0, "accepted": accepted, "grounding": 5 if accepted else 2,
                 "naturalness": 5, "style": 5, "reason": "fixture"} for accepted in [True, False]]})
    teacher = Teacher()
    result = list(reviewed_batches(cfg, {}, teacher, [{"prompt":"generate","evidence":[],"count":1}]))[0]
    assert result[2] is None and not result[1][1][0].accepted
