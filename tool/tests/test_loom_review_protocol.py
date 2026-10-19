"""Invalid audit receipts retry independently of candidate quality."""
from copy import deepcopy

import pytest
from test_loom_pilot import TurnTeacher
from test_loom_pipeline import record, setup

from persona_data.loom.generation import prior_feedback, review_dialogue
from persona_data.loom.store import Store
from persona_data.models import AdapterError


class ProtocolTeacher(TurnTeacher):
    def __init__(self, damage):
        super().__init__()
        self.damage, self.inputs = damage, []

    def call(self, purpose, instruction, data, schema):
        self.inputs.append(deepcopy(data))
        result, _, _ = super().call(purpose, instruction, data, schema)
        if len(self.inputs) == 1:
            value = result.turns[-1]
            if self.damage == "source":
                value.style_comparison.reference_id = "S99"
            elif self.damage == "quote":
                value.style_comparison.reply_quote = "TEST invented quote"
            elif self.damage == "source_quote":
                value.style_comparison.source_quote = "TEST invented source"
            elif self.damage == "missing":
                value.style_comparison = None
            elif self.damage == "history":
                value.history_used = [2 * value.assistant_index + 1]
            elif self.damage == "turns":
                result.turns.pop()
        return result, f"test-call-{len(self.inputs)}", "test-prompt"


@pytest.mark.parametrize("damage", ["source", "quote", "source_quote", "missing", "history", "turns"])
def test_protocol_retry_has_fresh_identity_without_consuming_candidate(tmp_path, damage):
    with Store(tmp_path) as store:
        setup(store)
        candidate = record(3)
        candidate.plan.run_fingerprint = "test-run"
        candidate.reviews = []
        teacher = ProtocolTeacher(damage)
        with pytest.raises(AdapterError) as exc:
            review_dialogue(store, teacher, candidate)
        assert exc.value.code == "review_protocol" and exc.value.retryable
        assert not store.objects("attempt_outcome") and not store.objects("reviewed")
        assert len(store.objects("review_protocol_failure")) == 1
        reviewed = review_dialogue(store, teacher, candidate)
        assert reviewed.reviews[-1].accepted
        assert [v["review_protocol_retry"] for v in teacher.inputs] == [0, 1]
        assert teacher.inputs[1]["previous_protocol_errors"]
        assert store.get("turn_review", candidate.id)["style_reference_ids"] == {"S01": "e1"}


def test_failed_turn_feedback_keeps_deterministic_errors(tmp_path):
    with Store(tmp_path) as store:
        setup(store)
        candidate = record(2)
        candidate.plan.run_fingerprint = "test-run"
        candidate.id = candidate.plan.id + ":run:test-run:attempt:0"
        candidate.messages[2].content = candidate.messages[2].content.replace("ヰヰ", "")
        candidate.reviews = []
        review_dialogue(store, TurnTeacher(), candidate)
        store.put("attempt_outcome", "test", {"plan_id": candidate.plan.id, "run_fingerprint": "test-run",
                  "attempt": 0, "status": "rejected", "reasons": ["turn:0:self_reference_missing_in_body"]})
        result = prior_feedback(store, candidate.plan, 1)
        assert result[0]["deterministic_errors"] == ["turn:0:self_reference_missing_in_body"]


def test_staff_material_is_not_a_voice_reference(tmp_path):
    with Store(tmp_path) as store:
        setup(store)
        other = store.get("evidence", "e1")
        other.update(id="staff", attribution="official_description", speaker="staff")
        store.put("evidence", "staff", other)
        candidate = record(2)
        candidate.plan.run_fingerprint = "test-run"
        candidate.plan.evidence_ids.append("staff")
        candidate.reviews = []
        teacher = ProtocolTeacher("none")
        review_dialogue(store, teacher, candidate)
        assert list(teacher.inputs[0]["style_references"]) == ["S01"]
        assert teacher.inputs[0]["style_references"]["S01"]["attribution"] == "first_person"
