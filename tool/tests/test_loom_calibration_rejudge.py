"""Rejudging restores omitted sources while keeping human choices out of prompts."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_loom_calibration_feedback import inputs  # noqa: F401
from test_loom_pipeline import record, setup

from persona_data.loom.calibration import PairJudgment, judge_pair
from persona_data.loom.calibration_feedback import analyze_draft
from persona_data.loom.calibration_rejudge import rejudge
from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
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


def test_preference_strategy_never_falls_back_to_shared_source_labels(tmp_path, inputs):  # noqa: F811
    bundle, draft, release, feedback = inputs
    with Store(tmp_path / "store") as store:
        setup(store)
        analyze_draft(store, bundle, draft, release, feedback)
        teacher = SimpleNamespace(identity={"model": "TEST"})
        with pytest.raises(ValueError, match="No independent"):
            rejudge(store, teacher, bundle, feedback, release, tmp_path / "blocked",
                    strategy="human_preferences_v1")
        assert not store.objects("teacher_call")


def test_preference_strategy_runs_only_with_other_source_human_choices(tmp_path, inputs):  # noqa: F811
    import json

    from persona_data.loom.prompt_packing import MARKER, unpack

    class Backend:
        config = SimpleNamespace(model="TEST", reasoning_effort="high")
        calls = 0

        def generate(self, prompt, schema):
            data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
            current = data["history"][-1]["content"].rsplit(" ", 1)[1]
            example = data["preference_examples"][0]
            assert example["id"] != current and example["winner"] == "A"
            expected = "TEST alternative" if current == "0" else "ヰヰ参加公开演出。回应1。ああ"
            assert example["A"] == expected
            assert "winner" not in data and "human_winner" not in data
            self.calls += 1
            return schema(winner="B", reason="TEST machine comparison using independent preference")

    bundle, draft, release, feedback = inputs
    with Store(tmp_path / "store") as store:
        setup(store)
        second_evidence = store.get("evidence", "e1")
        second_evidence.update(id="e2", document_id="d2", version_id="v2", group_ids=["source:2"])
        store.put("evidence", "e2", second_evidence)
        sources = read_rows(release / "conversations.jsonl")
        source = sources[1]
        source["plan"].update(family="f2", group_ids=["source:2"], evidence_ids=["e2"])
        for note in source["annotations"]:
            for claim in note["public_claims"]:
                claim["evidence_ids"] = ["e2"]
        write_rows(release / "conversations.jsonl", sources)
        alternatives = read_rows(bundle / "private-alternatives.jsonl")
        alternatives[1]["candidate"]["plan"] = deepcopy(source["plan"])
        alternatives[1]["candidate"]["annotations"] = deepcopy(source["annotations"])
        write_rows(bundle / "private-alternatives.jsonl", alternatives)
        manifest = json.loads((release / "manifest.json").read_text())
        manifest["files"]["conversations.jsonl"] = file_hash(release / "conversations.jsonl")
        write_json(release / "manifest.json", manifest)
        binding = json.loads((bundle / "binding.json").read_text())
        binding.update(release_manifest_sha256=file_hash(release / "manifest.json"),
                       alternatives_sha256=file_hash(bundle / "private-alternatives.jsonl"))
        write_json(bundle / "binding.json", binding)
        raw = json.loads(draft.read_text())
        raw["binding"] = binding
        write_json(draft, raw)
        analyze_draft(store, bundle, draft, release, feedback)
        backend = Backend()
        result = rejudge(store, Teacher(store, backend), bundle, feedback, release, tmp_path / "pref-output",
                         strategy="human_preferences_v1", max_new=2)
        assert result["complete"] and backend.calls == 2
        assert result["human_labels_in_judge_prompt"] and not result["target_human_label_in_judge_prompt"]
        assert result["preference_examples"]["min"] == 1
        assert not result["preference_examples"]["same_source_or_family_examples"]
        assert not result["approved_for_expansion"] and not approved_calibration(store)
