"""Rejudging restores omitted sources while keeping human choices out of prompts."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_loom_calibration_feedback import inputs  # noqa: F401
from test_loom_pipeline import record, setup

from persona_data.loom.calibration import PairJudgment, judge_pair
from persona_data.loom.calibration_feedback import analyze_draft
from persona_data.loom.calibration_rejudge import rejudge
from persona_data.loom.store import Store, read_rows
from persona_data.loom.teacher import Teacher
from persona_data.loom.training import approved_calibration


def test_pair_judge_receives_full_lyrics_interactions_style_and_memory(tmp_path):
    class Capture:
        def call(self, purpose, instruction, data, schema):
            self.data = deepcopy(data)
            return schema(winner="A", reason="TEST"), "call", "prompt"
    with Store(tmp_path) as store:
        setup(store)
        source = record(2)
        source.plan.interaction_ids = ["i1"]
        store.put("interaction", "i1", {"id": "i1", "reply": "TEST original interaction"})
        pair = {"history": [m.model_dump() for m in source.messages[:-1]],
                "A": "TEST A", "B": "TEST B", "winner": "B", "reason": "TEST SECRET HUMAN"}
        teacher = Capture()
        judge_pair(store, teacher, source, pair)
        assert teacher.data["songs"][0]["full_text"] == "ああ"
        assert teacher.data["interactions"][0]["reply"] == "TEST original interaction"
        assert teacher.data["style_references"]["S01"]["quote"] == "歌った。"
        assert teacher.data["context"] == source.plan.context.model_dump(mode="json")
        assert "winner" not in teacher.data and "reason" not in teacher.data
        assert "TEST SECRET HUMAN" not in str(teacher.data)


def test_rejudge_checkpoint_resume_does_not_regenerate_or_grant_approval(tmp_path, inputs):  # noqa: F811
    class Backend:
        config = SimpleNamespace(model="TEST", reasoning_effort="high")
        calls = 0

        def generate(self, prompt, schema):
            assert schema is PairJudgment
            assert "human_winner" not in prompt and "preferred_candidate" not in prompt
            assert "teacher_winner" not in prompt and "TEST SECRET HUMAN" not in prompt
            self.calls += 1
            return schema(winner="B", reason="TEST complete-context judgment")

    bundle, draft, release, feedback = inputs
    output = tmp_path / "rejudge"
    with Store(tmp_path / "store") as store:
        setup(store)
        analyze_draft(store, bundle, draft, release, feedback)
        backend = Backend()
        teacher = Teacher(store, backend)
        first = rejudge(store, teacher, bundle, feedback, release, output, max_new=1)
        assert not first["complete"] and first["prepared"] == 1 and not output.exists()
        assert backend.calls == 1
        second = rejudge(store, teacher, bundle, feedback, release, output, max_new=1)
        assert second["complete"] and backend.calls == 2
        assert second["new_summary"]["agreed"] == 1
        assert second["human_labels_in_judge_prompt"] is False
        assert len(read_rows(output / "calls.jsonl")) == 2
        assert not approved_calibration(store) and not store.objects("accepted")
        assert not store.objects("calibration") and not second["approved_for_expansion"]
        with pytest.raises(ValueError, match="immutable"):
            rejudge(store, teacher, bundle, feedback, release, output)
        # A second immutable diagnostic reuses all checkpoints without a fresh call.
        third = rejudge(store, teacher, bundle, feedback, release, tmp_path / "replayed", max_new=1)
        assert third["complete"] and backend.calls == 2
