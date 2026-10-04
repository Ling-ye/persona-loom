import json
import threading

from persona_data.build import reviewed_batches
from persona_data.models import AdapterError, CandidateBatch, Character, Config, ReviewBatch
from persona_data.store import Store


def test_rejected_duplicate_cannot_replace_accepted_sample(tmp_path):
    store = Store(tmp_path)
    store.save_build("build", "star", {}, 10)
    candidate = {"scenario": "原创场景", "messages": [], "evidence_ids": ["e1"], "category": "daily"}
    first = store.save_sample("build", "train", candidate, {"reason": "pass"}, True, 90)
    assert store.save_sample("build", "test", candidate, {"reason": "duplicate"}, False, 90) == first
    rows = store.samples("build")
    assert len(rows) == 1 and rows[0]["split"] == "train" and rows[0]["review"]["reason"] == "pass"
    store.close()


def test_parallel_batch_failure_preserves_other_results():
    barrier = threading.Barrier(2)
    cfg = Config(character=Character(id="star", name="星灯"), sources=[])
    class Teacher:
        def generate(self, prompt, schema):
            if schema is CandidateBatch:
                barrier.wait(timeout=5)
                if prompt == "fail":
                    raise AdapterError("teacher_unavailable", "fixture failure")
                return CandidateBatch.model_validate({"samples": [{
                    "category": "daily", "scenario": "原创测试场景", "evidence_ids": ["e1"],
                    "messages": [{"role": "user", "content": "如何画圆？"},
                                 {"role": "assistant", "content": "先尝试放松手腕，画一条连贯的线。"}]}]})
            assert schema is ReviewBatch
            payload = json.loads(prompt[prompt.index('{"character"'):])
            return ReviewBatch.model_validate({"reviews": [{
                "index": i, "accepted": True, "grounding": 5, "naturalness": 5, "style": 5, "reason": "fixture"
            } for i in range(len(payload["candidates"]))]})
    plans = [{"prompt": prompt, "evidence": [], "count": 1} for prompt in ["fail", "success"]]
    results = list(reviewed_batches(cfg, {}, Teacher(), plans))
    assert results[0][1] is None and isinstance(results[0][2], AdapterError)
    assert len(results[1][1][0]) == 1 and results[1][2] is None
