import copy
import json
from collections import Counter
from pathlib import Path

import pytest
from test_dataset_v2 import fixture_config, recipe_file, seed_corpus
from test_persona_singing import PersonaTeacher, persona_case

from persona_data.dataset_io import validate_export
from persona_data.lyrics import import_lyrics
from persona_data.models import AdapterError, Source, digest
from persona_data.persona_policy import MarkerDrafts, persona_errors, review_errors
from persona_data.pipeline import DataReviews, Dialogues, build_dataset, make_slots
from persona_data.recipe import PersonaPolicy, Recipe
from persona_data.singing import plan_lyrics
from persona_data.store import Store


def test_strong_exact_300_quotas():
    recipe = Recipe(target=300, persona={"enabled": True, "intensity": "strong", "self_reference": "Iii",
                                        "min_extra_markers_per_reply": 2},
                    lyrics={"enabled": True, "split_policy": "shared", "task_weights":
                            {"contextual": 70, "request_song": 20, "continue_song": 10}})
    slots = make_slots(recipe, 42)
    assert Counter(s["topic"] for s in slots) == {"daily": 180, "facts": 75, "uncertainty": 45}
    assert Counter(s["turns"] for s in slots) == {1: 100, 2: 100, 3: 100}
    assert Counter(s["singing_task"] for s in slots) == {"contextual": 210, "request_song": 60, "continue_song": 30}
    assert Counter(s["split"] for s in slots) == {"train": 240, "validation": 30, "test": 30}
    with pytest.raises(ValueError, match="Strong persona"):
        Recipe(persona={"intensity": "strong"})


def test_strong_annotations_and_semantic_checks():
    policy, messages, markers, annotations = persona_case()
    policy = PersonaPolicy(**(policy.model_dump() | {"intensity": "strong", "min_extra_markers_per_reply": 2}))
    markers.append({"id": "m2", "evidence_ids": ["e"]})
    for ann in annotations:
        ann["markers"].append(dict(ann["markers"][0], marker_id="m2"))
        ann["distinctive_marker_id"] = "m2"
    assert not persona_errors(messages, annotations, markers, policy, ["e"])
    missing = copy.deepcopy(annotations)
    missing[1]["markers"].pop()
    assert "missing_extra_persona_marker" in persona_errors(messages, missing, markers, policy, ["e"])
    annotations[1]["distinctive_marker_id"] = "fabricated"
    assert "missing_distinctive_persona_marker" in persona_errors(messages, annotations, markers, policy, ["e"])
    checks = [{"assistant_turn": i, "self_reference": True, "marker_supported": True,
               "context_appropriate": True, "distinctive_expression": True, "body_style": True} for i in range(2)]
    assert not review_errors({"persona_compliance": checks}, 2, True, "strong")
    checks[1]["body_style"] = False
    assert review_errors({"persona_compliance": checks}, 2, True, "strong")
    assert not review_errors({"persona_compliance": checks}, 2, True)


class StrongTeacher(PersonaTeacher):
    def generate(self, prompt, schema):
        data = json.loads(prompt[prompt.index('{"character"'):])
        if schema == Dialogues and data["recipe"]["name"] == "extension":
            heldout = getattr(self, "base_heldout_messages", [])
            assert all(dialogue not in data["avoid_dialogues"] for dialogue in heldout)
            if hasattr(self, "strong_batches"):
                self.strong_batches.append([s["slot_id"] for s in data["slots"]])
        result = super().generate(prompt, schema)
        if schema == MarkerDrafts:
            result.markers.append(result.markers[0].model_copy(update={"behavior": "React to an observation"}))
        if schema == Dialogues:
            # The fixture uses unique contexts so duplicate checks remain meaningful across builds.
            for row in result.samples:
                for message in row.messages:
                    for i in range(len(row.messages) // 2):
                        old_uid = digest([row.slot_id, i])
                        message.content = message.content.replace(old_uid, digest([row.slot_id, i, data["recipe"]["name"]]))
                if data["recipe"]["persona"]["intensity"] == "strong":
                    second = data["persona_markers"][1]
                    for ann in row.persona_annotations:
                        ann.markers.append(ann.markers[0].model_copy(update={"marker_id": second["id"]}))
                        ann.distinctive_marker_id = second["id"]
        if schema == DataReviews:
            if (data["plan"]["recipe"]["name"] == "extension"
                    and data["plan"]["slots"][0]["split"] == "train"
                    and getattr(self, "reject_remaining", 0)):
                self.reject_remaining -= 1
                rejected = result.reviews[0]
                rejected.accepted = False
                rejected.reason = "Fixture: retry one scattered slot per batch"
                self.scattered_rejections.append(rejected.slot_id)
            for review in result.reviews:
                for c in review.persona_compliance:
                    c.distinctive_expression = True
                    c.body_style = True
        return result


def test_extension_pilot_resume_immutable_base_and_tamper(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg.sources.append(Source(id="user_lyrics", channel="local", adapter="local_import", usages=[],
                              options={"content_type": "lyrics"}))
    seed_corpus(cfg).close()
    corpus = Store(cfg.workspace)
    corpus.save_artifact(cfg.character.id, "persona_markers",
                         {"markers": [], "training_amplification": "strong"})
    corpus.close()
    folder = tmp_path / "lyrics"
    folder.mkdir()
    for i in range(3):
        (folder / f"架空の歌{i}.txt").write_text("\n".join(f"架空の光{i}が揺れる{j}" for j in range(60)))
    import_lyrics(cfg, folder)
    teacher = StrongTeacher()
    common = dict(target=30, topics={"daily": 1}, turns=[1], organize_observed_dialogues=False,
                  persona={"enabled": True, "self_reference": "Iii"},
                  lyrics={"enabled": True, "split_policy": "shared", "require_all_songs_in_train": True,
                          "task_weights": {"contextual": 70, "request_song": 20, "continue_song": 10}})
    path = recipe_file(tmp_path, name="base", **common)
    base = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert base["status"] == "completed"
    old = json.loads((Path(base["output"]) / "provenance.json").read_text())
    teacher.base_heldout_messages = [[dict(m) for m in r["messages"] if m["role"] != "system"]
                                     for r in old["samples"] if r["split"] != "train"]
    for dialogue in teacher.base_heldout_messages:
        for m in dialogue:
            if m["role"] == "assistant":
                m["content"] = m["content"].rsplit("\n♪ ", 1)[0]
    common["persona"] |= {"intensity": "strong", "min_extra_markers_per_reply": 2}
    path = recipe_file(tmp_path, name="extension", **common)
    pilot = build_dataset(cfg, recipe_path=path, teacher=teacher, base_build_id=base["build_id"], max_new_samples=3)
    assert pilot["status"] == "pilot_ready" and pilot["accepted"] == 33
    assert validate_export(pilot["output"])["passed"]
    cfg.generation.parallel_batches = 3
    teacher.strong_batches = []
    teacher.scattered_rejections = []
    teacher.reject_remaining = 3
    done = build_dataset(cfg, recipe_path=path, teacher=teacher, base_build_id=base["build_id"])
    assert done["status"] == "completed" and done["accepted"] == 60
    assert done["build_id"] == pilot["build_id"]
    # Three failures from separate original batches are repaired in one full batch.
    assert len(teacher.scattered_rejections) == 3
    assert any(set(teacher.scattered_rejections) <= set(batch) for batch in teacher.strong_batches)
    report = validate_export(done["output"])
    assert report["counts"] == {"train": 48, "validation": 6, "test": 6}
    new = json.loads((Path(done["output"]) / "provenance.json").read_text())
    originals = {r["sample_id"]: r for r in old["samples"]}
    inherited = [r for r in new["samples"] if r["inherited_from"]]
    assert len(inherited) == 30
    for r in inherited:
        source = originals[r["inherited_from"]["sample_id"]]
        assert r["messages"] == source["messages"] and r["split"] == source["split"]
    calls = copy.deepcopy(teacher.calls.values)
    assert build_dataset(cfg, recipe_path=path, teacher=teacher, base_build_id=base["build_id"])["build_id"] == done["build_id"]
    assert teacher.calls.values == calls
    directory = Path(done["output"])
    assert len((directory / "additional_train.jsonl").read_text().splitlines()) == 24
    # Change inherited text in both JSONL and provenance and refresh checksums: lineage still rejects it.
    victim = next(r for r in new["samples"] if r["inherited_from"] and r["split"] == "train")
    victim["messages"][1]["content"] += " tampered"
    (directory / "provenance.json").write_text(json.dumps(new))
    (directory / "train.jsonl").write_text("".join(json.dumps({"messages":r["messages"]}) + "\n" for r in new["samples"] if r["split"] == "train"))
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in ["provenance.json", "train.jsonl"]:
        manifest["files"][name] = digest((directory / name).read_bytes())
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Inherited base dialogue changed"):
        validate_export(directory)
    cfg.sources[0].enabled = False
    with pytest.raises(AdapterError, match="source"):
        build_dataset(cfg, recipe_path=path, teacher=teacher, base_build_id=base["build_id"])


def test_shared_continuation_falls_back_to_song_with_enough_seen_pairs():
    recipe = Recipe(lyrics={"enabled": True, "split_policy": "shared"})
    lines = [{"id": f"{song}:{i}", "version_id": song, "title": song,
              "line_number": i, "text_key": f"{song}:{i}", "text": f"架空の光{song}{i}"}
             for song, length in (("short", 2), ("long", 4)) for i in range(length)]
    by_id = {line["id"]: line for line in lines}
    previous = []
    for song, starts in (("short", [0]), ("long", [0, 1, 2])):
        previous.append({"split": "train", "candidate": {
            "resources": [by_id[f"{song}:{i+1}"] for i in starts],
            "singing_task": {"continuations": [
                {"prompt_line": by_id[f"{song}:{i}"], "answer_line_id": f"{song}:{i+1}"}
                for i in starts]}}})
    slots = [{"slot_id": "test:0", "singing_task": "continue_song",
              "song_version_id": "short", "turns": 3}]
    pool = plan_lyrics(slots, {"lines": lines}, recipe, previous, "fixture", "test")
    assert slots[0]["song_version_id"] == "long"
    assert len(slots[0]["continuations"]) == 3
    for pair in slots[0]["continuations"]:
        assert pair["prompt_line"]["line_number"] + 1 == pool[pair["answer_line_id"]]["line_number"]
    assert all(pool[p["answer_line_id"]]["version_id"] == "long" for p in slots[0]["continuations"])
