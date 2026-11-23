import json

import pytest

from persona_data.loom.store import write_json
from persona_data.models import digest
from persona_loom.contracts import RunSpec
from persona_loom.research import ConflictReport, Extracted, Extraction, collect
from persona_loom.source_manifest import Snapshot, capture_snapshot


class Reviewer:
    def __init__(self):
        self.windows = []

    def generate(self, prompt, schema):
        if schema is ConflictReport:
            return ConflictReport(conflicts=[])
        context = json.loads(prompt.rsplit("\n", 1)[1])
        self.windows.append(context["text"])
        name = "星灯"
        quote = context["text"].split("：")[-1]
        return Extraction(source_class="user_reference", source_reason="原文", gaps=[], items=[
            Extracted(quote=quote, meaning="本人自述", kind=kind, topic=topic, speaker=name,
                      character_knows=True, knowledge_reason="有署名的当事人原话", suspected_conflict=False)
            for kind, topic in (("expression", "表达方式"), ("fact", "身份与设定"))
        ])


def fixture_entry(base, i, split, *, text=None):
    quote = f"星灯：我是第 {i} 届编辑。"
    text = text or "档案封面\n" + quote + "\n封底。"
    path = base / f"doc{i}.txt"
    path.write_text(text, encoding="utf-8")
    raw = base / f"raw{i}.html"
    raw.write_text("<main>" + text + "</main>", encoding="utf-8")
    return {
        "url": f"https://example.org/interview/{i}", "title": f"场景{i}", "text_file": path.name,
        "text_sha256": digest(text), "raw_file": raw.name, "raw_sha256": digest(raw.read_bytes()),
        "split": split, "windows": [{"start": text.index("星灯："), "end": text.index("\n封底")}],
    }


def prepare(tmp_path, entries):
    manifest = tmp_path / "works.sources.json"
    write_json(manifest, {"format": "persona-sources/1", "documents": entries})
    root = tmp_path / "run"
    write_json(root / "identity.json", {"selected": 0, "candidates": [
        {"name": "星灯", "aliases": [], "world": "原创", "description": ""}]})
    spec = RunSpec(character="星灯", model="base", sources=[str(manifest)], supplement_web=False)
    return root, spec


def test_snapshots_freeze_originals_and_preserve_explicit_split_and_absolute_offsets(tmp_path):
    entries = [fixture_entry(tmp_path, i, s) for i, s in enumerate(("validation", "test", "train"))]
    root, spec = prepare(tmp_path, entries)
    reviewer = Reviewer()
    report = collect(root, spec, reviewer, None)
    assert report["ready"] and len(reviewer.windows) == 3
    assert all(text.startswith("星灯：") and "封底" not in text for text in reviewer.windows)
    for doc, entry in zip(report["documents"], entries, strict=True):
        assert doc["source_split"] == entry["split"]
        original = root / doc["text_file"]
        assert original.read_bytes() == (tmp_path / entry["text_file"]).read_bytes()
        assert (original.parent / "original.raw").read_bytes() == (tmp_path / entry["raw_file"]).read_bytes()
        for evidence in (e for e in report["evidence"] if e["document_id"] == doc["id"]):
            assert evidence["url"] == entry["url"] and evidence["split"] == entry["split"]
            assert original.read_text()[evidence["start"]:evidence["end"]] == evidence["quote"]


def test_snapshots_conflicting_assignments_never_authorize_a_cross_split_duplicate(tmp_path):
    entries = [fixture_entry(tmp_path, 0, "train")]
    entries.append(fixture_entry(tmp_path, 1, "test", text=(tmp_path / "doc0.txt").read_text()))
    root, spec = prepare(tmp_path, entries)
    with pytest.raises(ValueError, match="不同分区"):
        collect(root, spec, Reviewer(), None)


def test_snapshot_verifies_raw_sha_and_confines_source_paths(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    snap = Snapshot.model_validate(fixture_entry(inputs, 0, "train"))
    file = inputs / "works.sources.json"
    write_json(file, {"format": "persona-sources/1", "documents": [snap.model_dump()]})
    (inputs / snap.raw_file).write_text("changed")
    with pytest.raises(ValueError, match="指纹不符"):
        capture_snapshot(tmp_path / "run", file, snap)
    (tmp_path / "outside").write_text("secret")
    with pytest.raises(ValueError, match="清单目录"):
        capture_snapshot(tmp_path / "run", file, snap.model_copy(update={"text_file": "../outside"}))
