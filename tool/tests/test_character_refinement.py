"""Focused revisions preserve provenance and never leak abandoned future dialogue."""
import copy
import json

import pytest
import yaml
from test_character_pipeline import FixtureTeacher
from test_character_voice import GenericReviewTeacher, voice_plan
from test_character_voice import voice_store as _voice_store

from persona_data.loom.character_refinement import refinement_plans, write_refinement
from persona_data.loom.contracts import PersonaSpec
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.pilot_diagnostic import verify_bundle
from persona_data.loom.store import file_hash, read_rows, write_json, write_rows
from persona_data.models import digest

voice_store = _voice_store


def seal(path, kind):
    write_json(path / "manifest.json", {"kind": kind, "files": {
        p.name: file_hash(p) for p in path.iterdir() if p.name != "manifest.json"}})


def inputs(store, character, tmp_path, *, turns=1):
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    plan = voice_plan(store, character).model_copy(update={"turns": turns})
    old = generate_dialogue(store, FixtureTeacher(), plan, persona).model_dump(mode="json")
    kept_plan = plan.model_copy(update={"id": "kept", "turns": 1})
    kept = generate_dialogue(store, FixtureTeacher(), kept_plan, persona).model_dump(mode="json")
    if turns > 1:
        old["messages"][2]["content"] = "SECRET_DISCARDED_FUTURE"
    baseline, review = tmp_path / "baseline", tmp_path / "review"
    write_rows(baseline / "records.jsonl", [old, kept])
    write_rows(baseline / "evidence.jsonl", store.objects("evidence"))
    write_rows(baseline / "characters.jsonl", [character])
    seal(baseline, "character_voice_preview_v1")
    binding = {"source_bundle_manifest_sha256": file_hash(baseline / "manifest.json"),
               "record_hashes": {r["id"]: digest(r) for r in [old, kept]}, "review_complete": True,
               "reviewer": "codex_agent", "authorization": {"human_review_performed": False}}
    write_json(review / "binding.json", binding)
    write_rows(review / "judgments.jsonl", [
        {"id": r["plan"]["id"], "record_id": r["id"], "record_sha256": digest(r), "decision": decision}
        for r, decision in [(old, "revise"), (kept, "keep")]])
    seal(review, "delegated_character_style_review_v1")
    notes = tmp_path / "notes.yaml"
    write_json(notes, {plan.id: {"opening": plan.opening, "guidance": ["EDITORIAL_OPENING_ONLY"]}})
    return baseline, review, notes


def test_only_selected_records_change_and_no_training_admission(voice_store, tmp_path):
    store, character = voice_store
    baseline, review, notes = inputs(store, character, tmp_path)
    binding, plans, originals, evidence, characters = refinement_plans(
        store, character.id, baseline, review, notes, {"model": "fixture"})
    assert [p.id for p in plans] == ["voice-fixture"]
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = GenericReviewTeacher()
    record = review_dialogue(store, teacher, generate_dialogue(store, teacher, plans[0], persona,
        opening_revision=binding["opening_guidance"][plans[0].id]))
    output = tmp_path / "output"
    report = write_refinement(store, binding, plans, originals, evidence, characters, [record], output)
    rows = read_rows(output / "records.jsonl")
    assert rows[1] == originals[1] and digest(rows[1]) == digest(originals[1])
    assert rows[0]["plan"]["run_fingerprint"] != originals[0]["plan"]["run_fingerprint"]
    assert report["retained"] == report["rewritten"] == 1 and not report["training_accepted"]
    assert not store.objects("accepted") and not store.objects("character_sample_review")
    assert verify_bundle(output)["kind"] == "character_refinement_preview_v1"
    assert file_hash(output / "engine/generation.py") == binding["engine"]["generation.py"]


def test_opening_notes_are_bound_and_only_reach_first_actor(voice_store, tmp_path):
    store, character = voice_store
    baseline, review, notes = inputs(store, character, tmp_path, turns=2)
    binding, plans, *_ = refinement_plans(store, character.id, baseline, review, notes, {"model": "fixture"})
    teacher = FixtureTeacher()
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    note = binding["opening_guidance"][plans[0].id]
    record = generate_dialogue(store, teacher, plans[0], persona, opening_revision=note)
    assert [purpose for purpose, _, _ in teacher.calls] == ["character_turn", "user_turn", "character_turn"]
    assert teacher.calls[0][2]["opening_revision"] == ["EDITORIAL_OPENING_ONLY"]
    assert all("opening_revision" not in data and "EDITORIAL_OPENING_ONLY" not in str(data)
               for _, _, data in teacher.calls[1:])
    assert "SECRET_DISCARDED_FUTURE" not in str(teacher.calls)
    assert "EDITORIAL_OPENING_ONLY" not in str(record.messages)
    bad = copy.deepcopy(note)
    bad["guidance"] = ["MUTATED_NOTE"]
    with pytest.raises(ValueError, match="binding"):
        generate_dialogue(store, teacher, plans[0], persona, opening_revision=bad)


@pytest.mark.parametrize("problem", ["manifest", "hash", "decision", "extra_note", "opening", "evidence"])
def test_changed_review_notes_or_evidence_fail_closed(voice_store, tmp_path, problem):
    store, character = voice_store
    baseline, review, notes = inputs(store, character, tmp_path)
    if problem in {"manifest", "hash"}:
        binding = json.loads((review / "binding.json").read_text())
        if problem == "manifest":
            binding["source_bundle_manifest_sha256"] = "wrong"
        else:
            binding["record_hashes"][next(iter(binding["record_hashes"]))] = "wrong"
        write_json(review / "binding.json", binding)
    elif problem == "decision":
        judgments = read_rows(review / "judgments.jsonl")
        judgments[0]["record_id"] = judgments[1]["record_id"]
        write_rows(review / "judgments.jsonl", judgments)
    elif problem in {"extra_note", "opening"}:
        data = yaml.safe_load(notes.read_text())
        if problem == "extra_note":
            data["kept"] = next(iter(data.values()))
        else:
            next(iter(data.values()))["opening"] = "another opening"
        write_json(notes, data)
    else:
        rows = read_rows(baseline / "evidence.jsonl")
        for row in rows:
            row["source_sha256"] = "altered"
        write_rows(baseline / "evidence.jsonl", rows)
        seal(baseline, "character_voice_preview_v1")
        binding = json.loads((review / "binding.json").read_text())
        binding["source_bundle_manifest_sha256"] = file_hash(baseline / "manifest.json")
        write_json(review / "binding.json", binding)
    seal(review, "delegated_character_style_review_v1")
    with pytest.raises(ValueError):
        refinement_plans(store, character.id, baseline, review, notes, {"model": "fixture"})


def test_independent_judge_cannot_see_editorial_guidance(voice_store, tmp_path):
    store, character = voice_store
    baseline, review, notes = inputs(store, character, tmp_path)
    binding, plans, *_ = refinement_plans(store, character.id, baseline, review, notes, {"model": "fixture"})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    actor = FixtureTeacher()
    record = generate_dialogue(store, actor, plans[0], persona,
        opening_revision=binding["opening_guidance"][plans[0].id])

    class Judge(GenericReviewTeacher):
        def call(self, purpose, instruction, data, schema):
            assert "opening_revision" not in data and "EDITORIAL_OPENING_ONLY" not in str(data)
            return super().call(purpose, instruction, data, schema)

    review_dialogue(store, Judge(), record)


def test_new_probe_cannot_reuse_an_unselected_validation_opening(voice_store, tmp_path):
    from persona_data.loom.character_voice_preview import preview_plans

    store, character = voice_store
    baseline = tmp_path / "baseline"
    write_rows(baseline / "samples.jsonl", [
        {"id": "first", "split": "train", "messages": [{"role": "user", "content": "训练开场"}]},
        {"id": "later", "split": "validation", "messages": [{"role": "user", "content": "已冻结的验证开场"}]},
    ])
    seal(baseline, "character_samples_v1")
    probes = tmp_path / "probes.yaml"
    write_json(probes, [{"id": "extension", "opening": "已冻结的验证开场", "user_goal": "继续交流",
                        "ending": "自然结束", "turns": 3}])
    with pytest.raises(ValueError, match="inherit their parent split"):
        preview_plans(store, character.id, baseline, {"model": "fixture"}, limit=1, probes=probes)
