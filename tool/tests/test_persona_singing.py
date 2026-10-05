"""Policy boundaries and complete shared-repertoire build regression tests."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from test_dataset_v2 import Teacher, fixture_config, recipe_file, seed_corpus

from persona_data.dataset_io import validate_export
from persona_data.lyrics import import_lyrics
from persona_data.models import Source, digest
from persona_data.persona_policy import MarkerDrafts, PersonaTurnReview, persona_errors, review_errors
from persona_data.pipeline import DataReviews, Dialogues, build_dataset, duplicate_reason, make_slots
from persona_data.recipe import PersonaPolicy, Recipe
from persona_data.singing import plan_lyrics, singing_errors


def test_exact_topic_and_singing_quotas():
    recipe = Recipe(target=200, lyrics={"enabled": True, "split_policy": "shared",
                                       "task_weights": {"contextual": 70, "request_song": 20, "continue_song": 10}})
    slots = make_slots(recipe, 42)
    for split, expected in (("train", (112, 32, 16)), ("validation", (14, 4, 2)), ("test", (14, 4, 2))):
        rows = [s for s in slots if s["split"] == split]
        tasks = Counter(s["singing_task"] for s in rows)
        assert tuple(tasks[k] for k in ("contextual", "request_song", "continue_song")) == expected
        assert Counter(s["topic"] for s in rows) == (
            {"daily": 96, "facts": 40, "uncertainty": 24} if split == "train"
            else {"daily": 12, "facts": 5, "uncertainty": 3})
        assert all(s["topic"] == "daily" for s in rows if s["singing_task"] != "contextual")
    assert slots == make_slots(recipe, 42)


def persona_case():
    policy = PersonaPolicy(enabled=True, self_reference="ヰヰ", habit_language="mixed")
    messages = [{"role": "user", "content": "你好"},
                {"role": "assistant", "content": "ヰヰ想想……なんというか，还想找更合适的词。"},
                {"role": "user", "content": "继续"},
                {"role": "assistant", "content": "ヰヰ很开心，谢谢你听这首歌。"}]
    marker = {"id": "m", "evidence_ids": ["e"]}
    annotations = [
        {"assistant_turn": 0, "self_reference_text": "ヰヰ想想",
         "markers": [{"marker_id": "m", "text": "なんというか", "evidence_ids": ["e"]}]},
        {"assistant_turn": 1, "self_reference_text": "ヰヰ很开心",
         "markers": [{"marker_id": "m", "text": "很开心", "evidence_ids": ["e"]}]},
    ]
    return policy, messages, [marker], annotations


def test_each_turn_and_true_body_annotations():
    policy, messages, markers, annotations = persona_case()
    assert persona_errors(messages, annotations, markers, policy, ["e"]) == []
    changed = copy.deepcopy(messages)
    changed[3]["content"] = "很开心，谢谢你。"
    assert "missing_self_reference" in persona_errors(changed, annotations, markers, policy, ["e"])
    changed[3]["content"] = "你说的「ヰヰ」是谁？"
    assert "missing_self_reference" in persona_errors(changed, annotations, markers, policy, ["e"])
    bad = copy.deepcopy(annotations)
    bad[1]["markers"][0]["text"] = "正文不存在"
    assert "invalid_persona_marker_annotation" in persona_errors(messages, bad, markers, policy, ["e"])
    assert "missing_extra_persona_marker" in persona_errors(messages, bad, markers, policy, ["e"])
    assert "invalid_persona_marker_annotation" in persona_errors(messages, annotations, markers, policy, [])


def test_semantic_review_and_mixed_language():
    policy, messages, markers, annotations = persona_case()
    messages[1]["content"] += "えっ"
    assert "too_many_japanese_habits" in persona_errors(messages, annotations, markers, policy, ["e"])
    assert review_errors({"persona_compliance": []}, 2, True)
    checks = [{"assistant_turn": i, "self_reference": True, "marker_supported": True,
               "context_appropriate": True} for i in range(2)]
    assert not review_errors({"persona_compliance": checks}, 2, True)
    checks[1]["self_reference"] = False
    assert review_errors({"persona_compliance": checks}, 2, True)


def test_requested_song_and_continuation_fail_closed():
    recipe = Recipe(lyrics={"enabled": True, "split_policy": "shared"})
    a = {"id": "a", "version_id": "song", "text": "春の日の光が揺れる", "line_number": 1,
         "start": 0, "end": 9, "text_key": "a", "split": "test"}
    b = a | {"id": "b", "text": "明日の空へ歩いてゆく", "line_number": 2, "text_key": "b"}
    bank = {"a": a, "b": b}
    resource = b | {"kind": "lyrics", "scope": "shared"}
    messages = [{"role": "user", "content": a["text"] + "，请接唱"},
                {"role": "assistant", "content": "ヰヰ接着唱。\n♪ " + b["text"]}]
    task = {"type": "continue_song", "song_version_id": "song", "title": "春",
            "continuations": [{"assistant_turn": 0, "prompt_line": a, "answer_line_id": "b"}]}
    assert not singing_errors(messages, [resource], task, bank, recipe.lyrics, "train")
    bad = copy.deepcopy(task)
    bad["continuations"][0]["prompt_line"]["line_number"] = 4
    assert "invalid_continuation" in singing_errors(messages, [resource], bad, bank, recipe.lyrics, "train")
    bad = task | {"type": "request_song", "song_version_id": "other", "title": "冬"}
    assert "wrong_requested_song" in singing_errors(messages, [resource], bad, bank, recipe.lyrics, "train")
    assert "missing_requested_song_title" in singing_errors(messages, [resource], bad, bank, recipe.lyrics, "train")


class PersonaTeacher(Teacher):
    def generate(self, prompt, schema):
        data = json.loads(prompt[prompt.index('{"character"'):])
        if schema == MarkerDrafts:
            self.calls.add(schema.__name__)
            return schema(markers=[{
                "behavior": "Describe a concrete observation", "context": "Public creative conversation",
                "original_phrases": ["I"], "localized_examples": ["I notice the details."],
                "evidence_ids": [e["id"] for e in data["evidence"]]}])
        if schema == Dialogues:
            self.calls.add(schema.__name__)
            rows = []
            marker = data["persona_markers"][0]
            support = marker["evidence_ids"][:1]
            for slot in data["slots"]:
                lines = list(data["lyrics"].values())
                if slot.get("song_version_id"):
                    lines = [line for line in lines if line["version_id"] == slot["song_version_id"]]
                messages, annotations, lyrics = [], [], []
                for i in range(slot["turns"]):
                    uid = digest([slot["slot_id"], i])
                    user = "Discuss this specific situation " + uid
                    if slot.get("singing_task") == "request_song":
                        user += " Sing " + slot["song_title"]
                    if slot.get("singing_task") == "continue_song":
                        pair = slot["continuations"][i]
                        user += " Continue " + pair["prompt_line"]["text"]
                        lid = pair["answer_line_id"]
                    else:
                        lid = lines[int(uid[:5], 16) % len(lines)]["id"]
                    answer = data["recipe"]["persona"]["self_reference"] + " notices a concrete detail " + uid
                    messages += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
                    annotations.append({"assistant_turn": i, "self_reference_text":
                                        data["recipe"]["persona"]["self_reference"] + " notices",
                                        "markers": [{"marker_id": marker["id"],
                                                     "text": "notices a concrete detail",
                                                     "evidence_ids": support}]})
                    lyrics.append(lid)
                rows.append({"slot_id": slot["slot_id"], "scenario": slot["scene"], "messages": messages,
                             "fact_evidence_ids": list(data["facts"])[:1] if slot["topic"] == "facts" else [],
                             "style_evidence_ids": support, "lyric_line_ids": lyrics,
                             "persona_annotations": annotations})
            return schema(samples=rows)
        if schema == DataReviews:
            by_id = {c["slot_id"]: c for c in data["candidates"]}
            assert len(data["rendered_previews"]) == len(by_id)
            for preview in data["rendered_previews"]:
                candidate = by_id[preview["slot_id"]]
                answers = [m["content"] for m in preview["messages"] if m["role"] == "assistant"]
                for i, answer in enumerate(answers):
                    line = data["plan"]["lyrics"][candidate["lyric_line_ids"][i]]
                    assert answer.endswith("\n♪ " + line["text"])
                    assert "♪" not in candidate["messages"][2 * i + 1]["content"]
            result = super().generate(prompt, schema)
            candidates = {c["slot_id"]: c for c in data["candidates"]}
            for review in result.reviews:
                review.persona_compliance = [
                    {"assistant_turn": i, "self_reference": True, "marker_supported": True,
                     "context_appropriate": True}
                    for i in range(len(candidates[review.slot_id]["messages"]) // 2)]
                # Pydantic assignment does not coerce dictionaries by default.
                review.persona_compliance = [
                    PersonaTurnReview(**c)
                    for c in review.persona_compliance]
            return result
        return super().generate(prompt, schema)


def test_shared_repertoire_build_resume_and_tamper_detection(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg.sources.append(Source(id="user_lyrics", channel="local", adapter="local_import", usages=[],
                              options={"content_type": "lyrics"}))
    store = seed_corpus(cfg)
    store.close()
    folder = tmp_path / "lyrics"
    folder.mkdir()
    for i in range(3):
        (folder / f"架空の歌{i}.txt").write_text(
            "\n".join(f"架空の歌{i}の光が揺れる{j}" for j in range(10)), encoding="utf-8")
    import_lyrics(cfg, folder)
    path = recipe_file(tmp_path, target=12, turns=[1], organize_observed_dialogues=False,
                       persona={"enabled": True, "self_reference": "Iii"},
                       lyrics={"enabled": True, "split_policy": "shared", "require_all_songs_in_train": True,
                               "task_weights": {"contextual": 70, "request_song": 20, "continue_song": 10}})
    teacher = PersonaTeacher()
    result = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert result["status"] == "completed"
    directory = result["output"]
    report = validate_export(directory)
    assert report["behavior"]["training_songs"] == 3
    assert report["behavior"]["self_reference_coverage"] == 1
    assert report["behavior"]["self_reference_mentions"] >= report["behavior"]["assistant_turns"]
    assert report["behavior"]["extra_marker_coverage"] == 1
    assert report["behavior"]["lyric_coverage"] == 1
    evaluation = [json.loads(line) for line in
                  (Path(directory) / "evaluation_prompts.jsonl").read_text().splitlines()]
    assert evaluation and all([m["role"] for m in row["messages"]] == ["system", "user"]
                              for row in evaluation)
    assert all(m["role"] == "user" for row in evaluation for m in row["followup_user_messages"])
    calls = dict(teacher.calls.values)
    again = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert again["build_id"] == result["build_id"] and teacher.calls.values == calls
    provenance = Path(directory) / "provenance.json"
    data = json.loads(provenance.read_text())
    data["samples"][0]["persona_annotations"][0]["markers"][0]["text"] = "forged text"
    provenance.write_text(json.dumps(data))
    manifest_path = provenance.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["provenance.json"] = digest(provenance.read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Persona/singing policy"):
        validate_export(directory)

    changed_recipe = yaml.safe_load(path.read_text())
    changed_recipe["persona"]["self_reference"] = "Nii"
    path.write_text(yaml.safe_dump(changed_recipe, allow_unicode=True))
    changed = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert changed["status"] == "completed" and changed["build_id"] != result["build_id"]
    new_provenance = json.loads((Path(changed["output"]) / "provenance.json").read_text())
    assert new_provenance["user_defined_persona"]["self_reference"] == "Nii"
    assert all("Nii notices" in m["content"] for row in new_provenance["samples"]
               for m in row["messages"] if m["role"] == "assistant")


def test_large_library_keeps_both_continuation_source_lines():
    recipe = Recipe(lyrics={"enabled": True, "split_policy": "shared"})
    lines = [{"id": str(i), "version_id": "song", "title": "春", "line_number": i + 1,
              "text": f"架空の光が揺れる{i}", "text_key": str(i), "split": "test"}
             for i in range(400)]
    slots = [{"slot_id": "train:0", "turns": 3, "singing_task": "continue_song",
              "song_version_id": "song"}]
    pool = plan_lyrics(slots, {"lines": lines, "songs": []}, recipe, [], "fixed", "train")
    for pair in slots[0]["continuations"]:
        assert pool[pair["prompt_line"]["id"]] == pair["prompt_line"]
        assert pair["answer_line_id"] in pool


def test_quoted_japanese_factual_names_do_not_count_as_habits():
    policy, messages, markers, annotations = persona_case()
    messages[1]["content"] = 'ヰヰ很开心。介绍可写：“由ヰ世界情緒演唱，香椎モイミ作曲。”'
    annotations[0]["self_reference_text"] = "ヰヰ很开心"
    annotations[0]["markers"][0]["text"] = "很开心"
    assert not persona_errors(messages, annotations, markers, policy, ["e"])


def test_shared_lyric_prefix_does_not_mask_new_dialogue_context():
    prefix = "架空の光が遠い空へ揺れて明日の扉をそっと開く" + "".join(chr(0x4E00 + i) for i in range(80))
    messages = [{"role": "user", "content": prefix + "我想在画房间时接这句。"},
                {"role": "assistant", "content": "ヰヰ想先找准感觉，再唱给你听，愿声音留住画面。"}]
    old = {"candidate": {
        "messages": [{"role": "user", "content": prefix + "我想在舞台起风时接这句。"},
                     {"role": "assistant", "content": "ヰヰ想先找准感觉，再唱给你听，愿声音留住舞台。"}],
        "singing_task": {"continuations": [{"prompt_line": {"text": prefix}}]}}}
    assert duplicate_reason(messages, [old], "ヰヰ") == "duplicate_dialogue"
    assert duplicate_reason(messages, [old], "ヰヰ", [prefix]) is None
    assert duplicate_reason(old["candidate"]["messages"], [old], "ヰヰ", [prefix]) == "duplicate_dialogue"


def test_quality_retry_resume_generates_new_attempts_without_changing_build(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg.generation.max_attempt_factor = 1
    store = seed_corpus(cfg)
    store.close()
    path = recipe_file(tmp_path, target=6, turns=[1], organize_observed_dialogues=False)

    class RejectOnce(Teacher):
        reject_phase = True

        def generate(self, prompt, schema):
            result = super().generate(prompt, schema)
            if schema == DataReviews and self.reject_phase:
                for review in result.reviews:
                    review.accepted = False
                    review.reason = "Retry this unsuitable response."
            return result

    teacher = RejectOnce()
    failed = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert failed["status"] == "insufficient_quality" and failed["accepted"] == 0
    teacher.reject_phase = False
    resumed = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert resumed["build_id"] == failed["build_id"]
    assert resumed["status"] == "completed" and resumed["accepted"] == 6

def test_continuation_requires_unique_nonnegative_turn_indices():
    recipe = Recipe(lyrics={"enabled": True, "split_policy": "shared"})
    a = {"id": "a", "version_id": "song", "text": "架空の光が揺れる", "line_number": 1,
         "start": 0, "end": 8, "text_key": "a", "split": "test"}
    b = a | {"id": "b", "text": "架空の明日へ歩く", "line_number": 2, "text_key": "b"}
    resource = b | {"kind": "lyrics", "scope": "shared"}
    messages = [{"role": "user", "content": a["text"]},
                {"role": "assistant", "content": "ヰヰ接唱。\n♪ " + b["text"]}] * 2
    task = {"type": "continue_song", "song_version_id": "song", "title": "架空",
            "continuations": [{"assistant_turn": 0, "prompt_line": a, "answer_line_id": "b"}] * 2}
    assert "missing_continuation" in singing_errors(
        messages, [resource, resource], task, {"a": a, "b": b}, recipe.lyrics, "train")
    task["continuations"] = [{"assistant_turn": -1, "prompt_line": a, "answer_line_id": "b"}]
    assert "invalid_continuation" in singing_errors(
        messages[:2], [resource], task, {"a": a, "b": b}, recipe.lyrics, "train")
