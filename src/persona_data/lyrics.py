"""Import user-supplied lyric files without crawling or treating lyrics as biography."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .models import AdapterError, Document, RawDocument, Reference, digest, now
from .quality import atomic_json
from .store import Store


def title_key(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).casefold()


def file_title(path):
    return re.sub(r"_[a-zA-Z0-9_-]+_\d{12,14}$", "", Path(path).stem)


def lyric_sources(config):
    return [s for s in config.selected() if s.channel == "local"
            and s.options.get("content_type") == "lyrics"]


def extract_lines(text, version_id, title, url, minimum=6, maximum=40):
    result, seen, offset = [], set(), 0
    for number, raw_line in enumerate(text.splitlines(keepends=True), 1):
        line = raw_line.strip()
        start = offset + len(raw_line) - len(raw_line.lstrip())
        offset += len(raw_line)
        if not minimum <= len(line) <= maximum or not re.search(r"[ぁ-ゖァ-ヺ一-龥]", line):
            continue
        if line in seen or re.search(r"<[|]|</?think>|[♪♫]", line):
            continue
        # Keep complete single source lines, not fragments cut from a long sentence.
        if any(line.count(a) != line.count(b) for a, b in (("「", "」"), ("『", "』"), ("（", "）"), ("(", ")"))):
            continue
        seen.add(line)
        result.append({"id": digest([version_id, number, line]), "version_id": version_id,
                       "title": title, "url": url, "text": line, "line_number": number,
                       "start": start, "end": start + len(line), "text_key": digest(line)})
    return result


def import_lyrics(config, directory, catalog_path=None, source_id="user_lyrics"):
    sources = {s.id: s for s in lyric_sources(config)}
    if source_id not in sources:
        raise AdapterError("disabled_lyric_source", "Select an enabled local source with content_type=lyrics")
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise AdapterError("missing_lyrics", f"Lyric directory not found: {directory}")
    paths = sorted(directory.glob("*.txt"))
    if not paths:
        raise AdapterError("missing_lyrics", "No TXT lyrics supplied; metadata does not count as lyrics")
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))["songs"] if catalog_path else []
    titles = defaultdict(list)
    for song in catalog:
        titles[title_key(song["title"])].append(song)
    prepared, seen = [], set()
    for path in paths:
        raw = path.read_bytes()
        if len(raw) > 1_000_000:
            raise AdapterError("too_large", path.name)
        try:
            text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            raise AdapterError("invalid_encoding", f"Expected UTF-8: {path.name}") from exc
        if not text.strip() or re.search(r"<(?:!doctype|html|body|script)\b", text, re.I):
            raise AdapterError("invalid_lyrics", f"Empty or HTML instead of lyrics: {path.name}")
        title = file_title(path)
        matches = titles[title_key(title)]
        if len(matches) > 1:
            raise AdapterError("ambiguous_song", title)
        song = matches[0] if matches else {}
        identity = "piapro:" + song["work_id"] if song else "lyrics:" + title_key(title)
        if identity in seen:
            raise AdapterError("duplicate_song_files", f"Choose one source file for {title}")
        seen.add(identity)
        url = song.get("url") or path.as_uri()
        doc = Document(
            identity=identity, url=url, title=title, text=text, language="ja",
            author=song.get("lyricist"), group_key="lyrics:" + title_key(title),
            metadata={"content_type": "lyrics", "input_origin": "user_supplied_file",
                      "performer": config.character.name, "lyricist": song.get("lyricist"),
                      "credit_status": "supplied" if song.get("lyricist") else "not_supplied",
                      "source_filename": path.name, "original_sha256": digest(raw),
                      "work_id": song.get("work_id"),
                      "license_status": "not_inferred_from_user_file",
                      "catalog_match": bool(song)},
        )
        if not extract_lines(text, "precheck", title, url):
            raise AdapterError("no_usable_lines", title)
        prepared.append((doc, RawDocument(reference=Reference(url=url), data=raw, mime="text/plain")))
    store = Store(config.workspace)
    try:
        store.configure(config)
        versions = []
        for doc, raw in prepared:
            version = store.save_document(config.character.id, source_id, doc, raw)
            versions.append({"version_id": version, "title": doc.title, "url": doc.url,
                             "original_sha256": doc.metadata["original_sha256"],
                             "source_filename": doc.metadata["source_filename"],
                             "catalog_match": doc.metadata["catalog_match"]})
        report = {"character": config.character.id, "source_id": source_id, "songs": len(versions),
                  "catalog_matches": sum(v["catalog_match"] for v in versions),
                  "input_origin": "user_supplied_files", "downloaded_by_agent": 0,
                  "versions": versions, "created_at": now()}
        atomic_json(Path(config.workspace) / "lyrics" / "import.json", report)
        return report
    finally:
        store.close()


def make_library(config, store, split_policy="grouped"):
    documents = [d for d in store.selected_documents(config, lyric_sources(config))
                 if d["document"]["metadata"].get("content_type") == "lyrics"]
    if len(documents) < 3:
        raise AdapterError("insufficient_lyrics", "Need lyrics from at least three independent songs")
    splits, clusters = store.assign_splits(config.character.id, documents, config.generation.seed)
    documents = [d for d in documents if d["id"] in splits]
    lines, songs = [], []
    for row in documents:
        doc = row["document"]
        entries = extract_lines(doc["text"], row["id"], doc["title"], doc["url"])
        for line in entries:
            line["split"] = splits[row["id"]]
            line["source_ids"] = sorted(row["source_ids"])
        lines.extend(entries)
        songs.append({"version_id": row["id"], "document_id": row["document_id"], "title": doc["title"],
                      "url": doc["url"], "split": splits[row["id"]], "cluster": clusters[row["id"]],
                      "raw_path": row["raw_path"], **doc["metadata"]})
    text_splits = defaultdict(set)
    for line in lines:
        text_splits[line["text_key"]].add(line["split"])
    # Even short identical refrains from different songs cannot cross the split boundary.
    rejected = {key for key, values in text_splits.items() if len(values) > 1} if split_policy == "grouped" else set()
    lines = [line for line in lines if line["text_key"] not in rejected]
    return {"character": config.character.id, "split_policy": split_policy, "songs": songs, "lines": lines, "splits": splits,
            "clusters": clusters, "cross_split_identical_lines_excluded": len(rejected),
            "line_counts": dict(Counter(line["split"] for line in lines))}


def check_capacity(library, rows, max_uses=5):
    needs = Counter()
    for row in rows:
        needs[row["split"]] += sum(m["role"] == "assistant" for m in row["messages"])
    for split, count in needs.items():
        keys = {line["text_key"] for line in library["lines"] if line["split"] == split}
        if len(keys) * max_uses < count:
            raise AdapterError("insufficient_lyrics", f"{split}: need {count} endings, capacity {len(keys)*max_uses}")
    return dict(needs)
