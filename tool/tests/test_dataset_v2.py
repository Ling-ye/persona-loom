import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from persona_data.build import EvidenceBatch, prepare_evidence
from persona_data.cli import app
from persona_data.dataset_io import export_dataset, validate_export
from persona_data.models import (
    AdapterError,
    Character,
    Config,
    Document,
    Generation,
    RawDocument,
    Reference,
    Segment,
    Source,
    digest,
)
from persona_data.pipeline import DataReviews, Dialogues, StyleProfile, build_dataset
from persona_data.recipe import Recipe
from persona_data.snapshot import publish_snapshot
from persona_data.store import SCHEMA, Store

TEXTS = [
    "I map rivers by following the bends, because straight lines miss their character.",
    "My baking notebook records the smell and colour of each loaf before its weight.",
    "When repairing clocks I listen carefully before touching the smallest spring.",
    "The garden surprised me: its quiet winter beds hid a whole patch of purple shoots.",
    "Playing the cello taught me that a pause can carry as much meaning as a melody.",
    "I enjoy building kites from bright paper and watching them turn in the wind.",
    "Taking photographs at dawn makes familiar streets look like places I have never visited.",
    "The old telescope showed a ring around Saturn, and I could hardly stop smiling.",
    "For my pottery class, I made a wide cup that sits comfortably between both palms.",
    "On steep trails I slow my steps and notice the small stones under my boots.",
]


def fixture_config(tmp_path, language="en", name="Rowan"):
    return Config(
        character=Character(id="person-" + digest(name)[:8], name=name, output_language=language),
        sources=[
            Source(
                id="speech",
                channel="local",
                adapter="local_import",
                attribution="first_person",
                usages=["facts", "style"],
            )
        ],
        workspace=str(tmp_path / "runtime"),
        generation=Generation(target_samples=12, batch_size=3, max_attempt_factor=2),
    )


def seed_corpus(config):
    store = Store(config.workspace)
    for i, answer in enumerate(TEXTS):
        question = f"Tell me about your {['river map', 'bread', 'clock', 'garden', 'cello', 'kite', 'photograph', 'telescope', 'cup', 'walk'][i]}."
        body = question + "\n" + answer
        doc = Document(
            identity=f"speech:{i}",
            url=f"https://example.org/interview-{i}",
            text=body,
            language="en",
            segments=[
                Segment(
                    text=answer,
                    speaker=config.character.name,
                    attribution="first_person",
                    preceding_question=question,
                    context="interview",
                    locator="answer:1",
                )
            ],
        )
        store.save_document(
            config.character.id,
            "speech",
            doc,
            RawDocument(reference=Reference(url=doc.url), data=body.encode(), mime="text/plain"),
        )
    return store


class Teacher:
    def __init__(self, fail_review=False, reject=False):
        self.calls = CounterFixture()
        self.fail_review = fail_review
        self.reject = reject

    def generate(self, prompt, schema):
        self.calls.add(schema.__name__)
        payload = json.loads(prompt[prompt.index('{"character"') :])
        if schema == EvidenceBatch:
            return schema(
                items=[
                    {
                        "version_id": d["version_id"],
                        "kind": kind,
                        "quote": d["segments"][0]["text"],
                        "meaning": "Publicly stated activity"
                        if kind == "facts"
                        else "Concrete personal expression",
                        "speaker": payload["character"]["name"],
                        "attribution": "first_person",
                        "confidence": 5,
                        "context": "interview",
                        "preceding_question": d["segments"][0]["preceding_question"],
                    }
                    for d in payload["documents"]
                    for kind in ("facts", "style")
                ]
            )
        if schema == StyleProfile:
            return schema(
                rules=[
                    {
                        "behavior": "Use concrete observations.",
                        "context": "Describing an activity",
                        "evidence_ids": [e["id"] for e in payload["evidence"]],
                    }
                ]
            )
        if schema == Dialogues:
            rows = []
            for slot in payload["slots"]:
                uid = digest(slot["slot_id"])
                lang = payload["character"]["output_language"]
                answer = {
                    "en": "Here is a thoughtful answer. ",
                    "ja": "そうですね、少し考えてみます。",
                    "zh-CN": "这件事让我有了新的想法。",
                }[lang] + uid
                original = slot.get("original")
                user = (
                    ("Translated question " + uid) if original else "Consider this distinct situation: " + uid
                )
                ids = [original["evidence_id"]] if original else list(payload["styles"])[:1]
                lines = list(payload["lyrics"])
                rows.append(
                    {
                        "slot_id": slot["slot_id"],
                        "scenario": uid,
                        "messages": [
                            m
                            for i in range(slot["turns"])
                            for m in [
                                {"role": "user", "content": user + str(i)},
                                {"role": "assistant", "content": answer + str(i)},
                            ]
                        ],
                        "fact_evidence_ids": list(payload["facts"])[:1] if slot["topic"] == "facts" else [],
                        "style_evidence_ids": ids,
                        "lyric_line_ids": [
                            lines[(int(uid[:5], 16) + i) % len(lines)] for i in range(slot["turns"])
                        ]
                        if lines
                        else [],
                    }
                )
            for row, slot in zip(rows, payload["slots"], strict=True):
                if slot["kind"] == "observed":
                    row["messages"] = [
                        {"role": "user", "content": slot["original"]["question"]},
                        {"role": "assistant", "content": slot["original"]["answer"]},
                    ]
            return schema(samples=rows)
        if schema == DataReviews:
            if self.fail_review:
                self.fail_review = False
                raise AdapterError("temporary", "fixture interrupted during review")
            return schema(
                reviews=[
                    {
                        "slot_id": c["slot_id"],
                        "accepted": not self.reject,
                        "grounding": 5,
                        "naturalness": 5,
                        "style": 5,
                        "reason": "Fixture automatic review",
                    }
                    for c in payload["candidates"]
                ]
            )
        raise AssertionError(schema)


class CounterFixture:
    def __init__(self):
        self.values = {}

    def add(self, key):
        self.values[key] = self.values.get(key, 0) + 1


def recipe_file(tmp_path, **values):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(Recipe(**values).model_dump()), encoding="utf-8")
    return path


def test_incremental_splits_revision_and_transitive_conflict(tmp_path):
    cfg = fixture_config(tmp_path)
    store = seed_corpus(cfg)
    before_docs = store.selected_documents(cfg)
    before, groups = store.assign_splits(cfg.character.id, before_docs)
    doc = Document(
        identity="brand-new",
        url="https://other.org/new",
        text="Unique newcomer discusses volcanoes and minerals.",
    )
    store.save_document(
        cfg.character.id,
        "speech",
        doc,
        RawDocument(reference=Reference(url=doc.url), data=doc.text.encode(), mime="text/plain"),
    )
    after, _ = store.assign_splits(cfg.character.id, store.selected_documents(cfg))
    assert all(after[k] == v for k, v in before.items())
    train = next(d for d in before_docs if before[d["id"]] == "train")
    heldout = next(d for d in before_docs if before[d["id"]] == "test")
    # A new version inherits its document identity even when all text changes.
    revision = Document.model_validate(train["document"]).model_copy(
        update={"text": "Completely revised account of fossils."}
    )
    new_id = store.save_document(
        cfg.character.id,
        "speech",
        revision,
        RawDocument(reference=Reference(url=revision.url), data=revision.text.encode(), mime="text/plain"),
    )
    changed, _ = store.assign_splits(cfg.character.id, store.selected_documents(cfg))
    assert changed[new_id] == "train"
    # A bridge now connects a prior held-out text with the training source URL.
    bridge = Document(identity="bridge", url=train["document"]["url"], text=heldout["document"]["text"])
    store.save_document(
        cfg.character.id,
        "speech",
        bridge,
        RawDocument(reference=Reference(url=bridge.url), data=bridge.text.encode(), mime="text/plain"),
    )
    final, _ = store.assign_splits(cfg.character.id, store.selected_documents(cfg))
    assert new_id not in final and heldout["id"] not in final
    assert store.split_report["conflicts"]
    store.close()


def test_evidence_is_append_only_and_old_build_keeps_reference(tmp_path):
    cfg = fixture_config(tmp_path)
    store = seed_corpus(cfg)
    vid = store.selected_documents(cfg)[0]["id"]
    first = store.put_evidence(
        cfg.character.id, vid, {"kind": "style", "quote": "Original", "meaning": "First interpretation"}
    )
    second = store.put_evidence(
        cfg.character.id, vid, {"kind": "style", "quote": "Original", "meaning": "Revised interpretation"}
    )
    assert first["id"] != second["id"]
    assert len(store.evidence_for(cfg.character.id, [vid])) == 2
    assert (
        store.put_evidence(
            cfg.character.id, vid, {"kind": "style", "quote": "Original", "meaning": "First interpretation"}
        )
        == first
    )
    store.save_build(
        "old", cfg.character.id, {"evidence_ids": [first["id"]]}, 1, profile={"evidence_ids": [first["id"]]}
    )
    with pytest.raises(ValueError, match="new build"):
        store.save_build(
            "old",
            cfg.character.id,
            {"evidence_ids": [second["id"]]},
            1,
            profile={"evidence_ids": [second["id"]]},
        )
    assert store.build("old")["profile"]["evidence_ids"] == [first["id"]]
    store.close()


def test_migration_backup_and_published_snapshot_guard(tmp_path):
    old = tmp_path / "runtime"
    old.mkdir()
    with sqlite3.connect(old / "corpus.sqlite") as db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO meta VALUES('schema_version','1')")
    store = Store(old)
    assert store.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    backups = list(old.glob("corpus.v1-backup-*.sqlite"))
    assert len(backups) == 1
    with sqlite3.connect(backups[0]) as db:
        assert db.execute("SELECT value FROM meta").fetchone()[0] == "1"
    store.close()
    Store(old).close()
    assert len(list(old.glob("corpus.v1-backup-*.sqlite"))) == 1
    (old / "snapshot.json").write_text("{}")
    with pytest.raises(ValueError, match="immutable"):
        Store(old)


@pytest.mark.parametrize("language,name", [("en", "Rowan"), ("ja", "Mio"), ("zh-CN", "星灯")])
def test_general_pipeline_languages_and_replay(tmp_path, language, name):
    cfg = fixture_config(tmp_path, language, name)
    store = seed_corpus(cfg)
    store.close()
    recipe = recipe_file(tmp_path, target=12, organize_observed_dialogues=False)
    teacher = Teacher()
    result = build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    assert result["accepted"] == 12 and result["status"] == "completed"
    root = Path(result["output"])
    assert validate_export(root)["counts"] == {"train": 10, "validation": 1, "test": 1}
    data = json.loads((root / "provenance.json").read_text())
    assert all(r["origin"] == "synthetic" for r in data["samples"])
    assert all("♪" not in m["content"] for r in data["samples"] for m in r["messages"])
    calls = dict(teacher.calls.values)
    again = build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    assert again["build_id"] == result["build_id"]
    assert teacher.calls.values == calls
    assert not json.loads((root / "manifest.json").read_text())["human_verified"]


def test_resume_reuses_generated_batch_and_reports_shortfall(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    recipe = recipe_file(tmp_path, target=3, organize_observed_dialogues=False)
    teacher = Teacher(fail_review=True)
    with pytest.raises(AdapterError, match="interrupted"):
        build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    generated = teacher.calls.values["Dialogues"]
    result = build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    assert result["accepted"] == 3
    assert teacher.calls.values["Dialogues"] == generated + 2
    other = recipe_file(tmp_path, name="reject", target=3, organize_observed_dialogues=False)
    result = build_dataset(cfg, recipe_path=other, teacher=Teacher(reject=True))
    assert result["accepted"] == 0 and len(result["gaps"]) == 3
    assert validate_export(result["output"])["passed"]


def test_observed_and_translated_origin(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    recipe = recipe_file(tmp_path, target=3, topics={"daily": 1}, turns=[1])
    result = build_dataset(cfg, recipe_path=recipe, teacher=Teacher())
    records = json.loads((Path(result["output"]) / "provenance.json").read_text())["samples"]
    assert {r["origin"] for r in records} == {"observed"}
    assert all(r["messages"][-1]["content"] in TEXTS for r in records)
    cfg.character.output_language = "zh-CN"
    result = build_dataset(cfg, recipe_path=recipe, teacher=Teacher())
    records = json.loads((Path(result["output"]) / "provenance.json").read_text())["samples"]
    assert {r["origin"] for r in records} == {"translated"}


def test_snapshot_is_derived_and_restorable(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    result = build_dataset(
        cfg, recipe_path=recipe_file(tmp_path, target=3, organize_observed_dialogues=False), teacher=Teacher()
    )
    destination = tmp_path / "published"
    report = publish_snapshot(cfg, destination)
    assert report["files"] > 5
    frozen_manifest = json.loads((destination / "snapshot.json").read_text())
    assert not any(name.endswith(("-wal", "-shm")) for name in frozen_manifest["files"])
    frozen_db = sqlite3.connect(destination / frozen_manifest["database"])
    try:
        assert frozen_db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert frozen_db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        # Even an open read connection must not introduce untracked snapshot files.
        assert not list(destination.glob("*.sqlite-wal"))
        assert not list(destination.glob("*.sqlite-shm"))
    finally:
        frozen_db.close()
    for name, sha in json.loads((destination / "snapshot.json").read_text())["files"].items():
        assert digest((destination / name).read_bytes()) == sha
    spec = importlib.util.spec_from_file_location(
        "restore", Path(__file__).parents[1] / "scripts/restore_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.restore(destination, tmp_path / "restored")
    assert validate_export(tmp_path / "restored/exports" / result["build_id"])["passed"]
    with pytest.raises(ValueError, match="new snapshot"):
        publish_snapshot(cfg, destination)


def test_cli_build_recipe_and_offline_validation(tmp_path):
    from click import unstyle
    runner = CliRunner()
    assert "--recipe" in unstyle(runner.invoke(app, ["build", "--help"]).stdout)
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    result = build_dataset(
        cfg, recipe_path=recipe_file(tmp_path, target=3, organize_observed_dialogues=False), teacher=Teacher()
    )
    path = tmp_path / "config.json"
    path.write_text(cfg.model_dump_json())
    response = runner.invoke(app, ["validate", result["build_id"], "--config", str(path)])
    assert response.exit_code == 0, response.stdout
    cfg.character.id = "different-person"
    path.write_text(cfg.model_dump_json())
    response = runner.invoke(app, ["validate", result["build_id"], "--config", str(path)])
    assert response.exit_code == 1 and "selected character" in response.stdout
    root = Path(result["output"])
    (root / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        validate_export(root)


@pytest.mark.parametrize("observed", [False, True])
def test_optional_lyrics_use_same_build_and_export_contract(tmp_path, observed):
    from persona_data.lyrics import import_lyrics

    cfg = fixture_config(tmp_path)
    cfg.sources.append(
        Source(
            id="user_lyrics",
            channel="local",
            adapter="local_import",
            usages=[],
            options={"content_type": "lyrics"},
        )
    )
    seed_corpus(cfg).close()
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    for title, text in {
        "wind": "やわらかな風を追いかけて\n新しい朝へ歩きだそう\n",
        "rain": "雨音を数えて待っていた\n窓の向こうに虹が見える\n",
        "night": "夜空の星に手を伸ばした\n遠い明かりが道を照らす\n",
    }.items():
        (incoming / (title + ".txt")).write_text(text, encoding="utf-8")
    import_lyrics(cfg, incoming)
    store = Store(cfg.workspace)
    docs = store.selected_documents(cfg)
    from persona_data.quality import assign_splits

    speech = [d for d in docs if d["document"]["metadata"].get("content_type") != "lyrics"]
    splits, _ = assign_splits(speech)
    for row, split in zip(
        [d for d in docs if d["id"] not in splits], ["train", "validation", "test"], strict=True
    ):
        splits[row["id"]] = split
    store.save_build("historical-splits", cfg.character.id, {"splits": splits}, 0)
    store.close()
    recipe = recipe_file(
        tmp_path,
        name="with-lyrics",
        target=3,
        topics={"daily": 1},
        turns=[1],
        organize_observed_dialogues=observed,
        lyrics={"enabled": True},
    )
    result = build_dataset(cfg, recipe_path=recipe, teacher=Teacher())
    assert result["accepted"] == 3
    root = Path(result["output"])
    records = json.loads((root / "provenance.json").read_text())["samples"]
    assert all(len(r["resources"]) == 1 for r in records)
    assert {r["origin"] for r in records} == ({"rewritten"} if observed else {"synthetic"})
    assert all(r["messages"][-1]["content"].endswith("\n♪ " + r["resources"][0]["text"]) for r in records)
    assert validate_export(root)["passed"]
    publication = tmp_path / "lyric-snapshot"
    publish_snapshot(cfg, publication)
    catalog = json.loads((publication / "songs/catalog.json").read_text())
    assert catalog["downloaded_lyrics"] == 3
    for song in catalog["songs"]:
        assert song["full_text"] == (incoming / song["source_filename"]).read_text()
        assert digest((publication / song["lyrics_path"]).read_bytes()) == song["original_sha256"]


def test_short_attributed_context_is_extracted_without_overwriting_revision(tmp_path):
    cfg = fixture_config(tmp_path)
    store = Store(cfg.workspace)
    doc = Document(
        identity="short-post",
        url="https://example.org/short",
        text="A small surprise!\nThanks!",
        language="en",
        segments=[
            Segment(
                text="Thanks!",
                speaker=cfg.character.name,
                attribution="first_person",
                preceding_question="A small surprise!",
                context="reply",
            )
        ],
    )
    vid = store.save_document(
        cfg.character.id,
        "speech",
        doc,
        RawDocument(reference=Reference(url=doc.url), data=doc.text.encode(), mime="text/plain"),
    )
    docs = store.selected_documents(cfg)
    evidence = prepare_evidence(cfg, store, docs, Teacher())
    assert any(e["quote"] == "Thanks!" and e["preceding_question"] == "A small surprise!" for e in evidence)
    old_ids = {e["id"] for e in evidence}
    cfg.generation.reasoning_effort = "high"
    updated = prepare_evidence(cfg, store, docs, Teacher())
    assert not old_ids & {e["id"] for e in updated}
    assert old_ids <= {e["id"] for e in store.evidence_for(cfg.character.id, [vid])}
    store.close()


def test_archived_200_samples_export_without_mutating_snapshot(tmp_path):
    snapshot = Path(__file__).parents[2] / "data/Isekaijoucho"
    if not snapshot.exists():
        pytest.skip("Repository snapshot is not included in this package")
    before = digest((snapshot / "Isekaijoucho.sqlite").read_bytes())
    spec = importlib.util.spec_from_file_location(
        "restore_archive", Path(__file__).parents[1] / "scripts/restore_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = tmp_path / "runtime"
    module.restore(snapshot, runtime)
    store = Store(runtime)
    bid = "93162d94e197506450e99a19"  # Frozen legacy build; the latest published build may change.
    build = store.build(bid)
    cfg = Config(
        character=Character(id="isekaijoucho", name="ヰ世界情緒"),
        sources=[Source.model_validate(s) for s in build["snapshot"]["sources"]],
        workspace=str(runtime),
    )
    root = export_dataset(cfg, store, bid)
    report = validate_export(root)
    assert report["counts"] == {"train": 160, "validation": 20, "test": 20}
    source = json.loads((snapshot / "reviews" / bid / "review.json").read_text())
    exported = json.loads((root / "provenance.json").read_text())["samples"]
    original = source["samples"] if isinstance(source, dict) else source
    assert {digest(r["messages"]) for r in exported} == {digest(r["messages"]) for r in original}
    store.close()
    assert digest((snapshot / "Isekaijoucho.sqlite").read_bytes()) == before


def test_demo_collects_original_segments_and_builds_in_separate_workspace(tmp_path):
    from persona_data.engine import collect
    from persona_data.models import load_config

    cfg = load_config(Path(__file__).parents[1] / "configs/person-demo.yaml")
    cfg.workspace = str(tmp_path / "demo")
    assert collect(cfg, search=False)["accepted"] == 10
    result = build_dataset(
        cfg,
        recipe_path=Path(__file__).parents[1] / "configs/public-style.recipe.yaml",
        target=12,
        teacher=Teacher(),
    )
    assert result["accepted"] == 12
    coverage = json.loads((Path(result["output"]) / "coverage.json").read_text())
    assert coverage["attributed_segments"] == 10
    assert coverage["source_groups"] == 10
    assert coverage["paired_segments"] == 10
    assert coverage["style_excerpts"] == 10
    assert validate_export(result["output"])["passed"]


def test_insufficient_profile_keeps_coverage_and_rejects_other_speaker(tmp_path):
    cfg = fixture_config(tmp_path)
    store = seed_corpus(cfg)
    docs = store.selected_documents(cfg)
    # An extractor cannot relabel another explicitly recorded speaker as the target.
    doc = Document(
        identity="other-speaker",
        url="https://example.org/other",
        text="What did you think?\nThat looks good.",
        language="en",
        segments=[
            Segment(
                text="That looks good.",
                speaker="Another guest",
                attribution="first_person",
                preceding_question="What did you think?",
            )
        ],
    )
    version = store.save_document(
        cfg.character.id,
        "speech",
        doc,
        RawDocument(reference=Reference(url=doc.url), data=doc.text.encode(), mime="text/plain"),
    )
    evidence = prepare_evidence(
        cfg, store, [d for d in store.selected_documents(cfg) if d["id"] == version], Teacher()
    )
    assert not any(e["kind"] == "style" for e in evidence)
    store.close()
    # Separate small corpus has too little evidence; it must not invent a persona profile.
    cfg.workspace = str(tmp_path / "small")
    store = Store(cfg.workspace)
    original = Document.model_validate(docs[0]["document"])
    store.save_document(
        cfg.character.id,
        "speech",
        original,
        RawDocument(reference=Reference(url=original.url), data=original.text.encode(), mime="text/plain"),
    )
    store.close()
    teacher = Teacher()
    with pytest.raises(AdapterError, match="five attributed excerpts"):
        build_dataset(cfg, teacher=teacher)
    assert teacher.calls.values.get("StyleProfile", 0) == 0
    coverage = json.loads((Path(cfg.workspace) / "coverage.json").read_text())
    assert coverage["style_excerpts"] == 1


def test_export_invalidates_stale_framework_report_and_requires_hashes(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    result = build_dataset(
        cfg, recipe_path=recipe_file(tmp_path, target=3, organize_observed_dialogues=False), teacher=Teacher()
    )
    root = Path(result["output"])
    report = root / "llamafactory_validation.json"
    report.write_text(json.dumps({"passed": True, "files": {"train.jsonl": "old-content"}}))
    store = Store(cfg.workspace)
    export_dataset(cfg, store, result["build_id"])
    store.close()
    assert json.loads(report.read_text())["status"] == "export_changed"
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"].pop("provenance.json")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        validate_export(root)


def test_existing_build_split_assignments_seed_migration(tmp_path):
    from persona_data.quality import assign_splits

    cfg = fixture_config(tmp_path)
    store = seed_corpus(cfg)
    docs = store.selected_documents(cfg)
    historical, _ = assign_splits(docs, seed=17)
    store.save_build("frozen", cfg.character.id, {"splits": historical}, 0)
    actual, _ = store.assign_splits(cfg.character.id, docs, seed=99)
    assert actual == historical
    assert store.build("frozen")["snapshot"]["splits"] == historical
    store.close()


def test_generation_effort_change_reuses_frozen_evidence_stage(tmp_path, monkeypatch):
    import persona_data.pipeline as pipeline

    cfg = fixture_config(tmp_path)
    cfg.generation.reasoning_effort = "high"
    cfg.generation.evidence_reasoning_effort = "xhigh"
    seed_corpus(cfg).close()
    calls = []

    class Backend(Teacher):
        def __init__(self, generation, workspace):
            super().__init__()
            self.effort = generation.reasoning_effort

        def generate(self, prompt, schema):
            calls.append((schema.__name__, self.effort))
            return super().generate(prompt, schema)

    monkeypatch.setattr(pipeline, "CodexCLI", Backend)
    recipe = recipe_file(tmp_path, target=3, organize_observed_dialogues=False)
    first = build_dataset(cfg, recipe_path=recipe)
    evidence_calls = sum(name == "EvidenceBatch" for name, _ in calls)
    assert evidence_calls and all(effort == "xhigh" for name, effort in calls if name == "EvidenceBatch")
    assert all(effort == "high" for name, effort in calls if name != "EvidenceBatch")
    first_data = json.loads((Path(first["output"]) / "provenance.json").read_text())
    cfg.generation.reasoning_effort = "medium"
    second = build_dataset(cfg, recipe_path=recipe)
    assert sum(name == "EvidenceBatch" for name, _ in calls) == evidence_calls
    second_data = json.loads((Path(second["output"]) / "provenance.json").read_text())
    assert first_data["snapshot"]["evidence_ids"] == second_data["snapshot"]["evidence_ids"]
    assert first["build_id"] != second["build_id"]
