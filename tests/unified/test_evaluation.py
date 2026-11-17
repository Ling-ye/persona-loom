import json

import pytest

from persona_data.loom.store import write_json, write_rows
from persona_loom.evaluation import (
    SEMANTIC_RUBRIC,
    Judgment,
    anchor_quote,
    judge,
    judging_conversation,
    validated_verdict,
)


def test_semantic_judge_has_training_sources_without_unrelated_heldout_evidence(tmp_path):
    write_json(tmp_path / "research.json", {
        "character": {"name": "example"},
        "evidence": [
            {"id": "train-fact", "split": "train", "status": "eligible"},
            {"id": "train-voice", "split": "train", "status": "eligible"},
            {"id": "quarantined", "split": "train", "status": "needs_review"},
            {"id": "heldout-fact", "split": "test", "status": "eligible"},
            {"id": "unrelated-heldout", "split": "test", "status": "eligible"},
        ],
    })
    write_rows(tmp_path / "evaluation/development.jsonl", [{"id": "voice", "evidence_ids": []}])
    write_rows(tmp_path / "evaluation/heldout.jsonl", [{"id": "unknown", "evidence_ids": ["heldout-fact"]}])
    result = tmp_path / "results"
    write_rows(result / "responses.jsonl", [
        {"case_id": "voice", "turn": 0, "messages": [{"role": "user", "content": "Hello."}],
         "text": "A response grounded in training."},
        {"case_id": "unknown", "turn": 0, "messages": [{"role": "user", "content": "What happened?"}],
         "text": "I do not know."},
    ])

    class Judge:
        def __init__(self):
            self.identity = {"backend": "fixture"}
            self.requests = []

        def generate(self, prompt, schema):
            assert "no_identity_v1仅表示学生输入没有角色提示词" in prompt
            self.requests.append(json.loads(prompt.split("\n", 1)[1]))
            assert schema is Judgment
            return Judgment(identity=True, factual_support=True, expression=True,
                relationship_boundary=True, memory=True, responsiveness=True,
                general_correctness=True, reasons=[], failure_quotes=[])

    backend = Judge()
    assert judge(tmp_path, result, backend)["cases"] == 2
    assert {e["id"] for e in backend.requests[0]["evidence"]} == {"train-fact", "train-voice"}
    assert {e["id"] for e in backend.requests[1]["evidence"]} == {"train-fact", "train-voice", "heldout-fact"}
    assert backend.requests[0]["rubric"] == SEMANTIC_RUBRIC
    assert backend.requests[0]["actual_conversation"][-1]["content"] == "A response grounded in training."


def test_judge_uses_each_actual_message_once_and_checks_continuity():
    first_user = {"role": "user", "content": "My name is first."}
    first_answer = {"role": "assistant", "content": "Hello first."}
    update = {"role": "user", "content": "Actually use second."}
    rows = [
        {"turn": 0, "messages": [first_user], "text": first_answer["content"], "rendered_prompt": "duplicate"},
        {"turn": 1, "messages": [first_user, first_answer, update], "text": "Hello second.",
         "rendered_prompt": "another duplicate", "finish_reason": "length", "output_tokens": 384},
    ]
    conversation, limits = judging_conversation(rows)
    assert conversation == [first_user, first_answer, update, {"role": "assistant", "content": "Hello second."}]
    assert limits[-1]["finish_reason"] == "length"
    rows[1]["messages"][1] = {"role": "assistant", "content": "Invented prior answer."}
    with pytest.raises(ValueError, match="历史不连续"):
        judging_conversation(rows)


def test_judge_does_not_reuse_a_different_rubric(tmp_path):
    write_json(tmp_path / "semantic.json", {"rubric": "persona-loom-semantic-v1"})
    with pytest.raises(ValueError, match="口径已变化"):
        judge(tmp_path, tmp_path, None)


def test_quote_anchor_recovers_original_markdown_and_rejects_fabricated_text():
    replies = ["**瞬间的灵感迸发**：我的回答。", "下一轮。"]
    anchored = anchor_quote("瞬间的灵感迸发：我的回答。", replies)
    assert anchored in replies[0]
    assert anchor_quote("瞬间的灵感迸发：另一个回答。", replies) is None
    assert anchor_quote("我的回答。\n下一轮。", replies) is None


def test_bad_quote_is_repaired_using_only_real_assistant_turns(tmp_path):
    original = Judgment(identity=False, factual_support=True, expression=True, relationship_boundary=True,
        memory=True, responsiveness=True, general_correctness=True, reasons=["wrong identity"],
        failure_quotes=["Text the assistant never said."])

    class RepairJudge:
        def __init__(self):
            self.identity = {"backend": "fixture"}
            self.calls = 0

        def generate(self, prompt, schema):
            self.calls += 1
            verdict = original.model_dump(exclude={"failure_quotes"})
            with pytest.raises(ValueError):
                schema.model_validate({**verdict, "failure_turns": [2]})
            return schema.model_validate({**verdict, "failure_turns": [1]})

    backend = RepairJudge()
    replies = [{"text": "First answer."}, {"text": "I am the base model."}]
    score = validated_verdict(tmp_path, "identity", replies, original, "{}", backend)
    assert backend.calls == 1
    assert score["identity"] is False
    assert score["failure_quotes"] == [replies[1]["text"]]
    assert score["quote_repair"]["assistant_turns"] == [1]
    rejected = json.loads((tmp_path / score["quote_repair"]["rejected_receipt"]).read_text())
    assert rejected["rejected"] == original.model_dump()
