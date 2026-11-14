"""Generate new snapshots from the corpus; never maintain catalog and body separately."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .lyrics import make_library
from .models import digest, now
from .quality import atomic_json
from .store import Store, decode_job_state, encode_job_state


def publish_snapshot(config, destination):
    destination = Path(destination).resolve()
    workspace = Path(config.workspace).resolve()
    if destination.exists() or destination == workspace or workspace.is_relative_to(destination):
        raise ValueError("Choose a new snapshot directory that does not contain the runtime workspace")
    store = Store(workspace)
    try:
        characters = {r[0] for r in store.db.execute("SELECT DISTINCT character FROM documents")}
        if characters - {config.character.id}:
            raise ValueError("Publish from a workspace containing only the selected person")
        lyrics = store.selected_documents(config, purpose="lyrics")
        latest = store.db.execute(
            "SELECT snapshot FROM builds WHERE character=? ORDER BY created_at DESC LIMIT 1",
            (config.character.id,),
        ).fetchone()
        policy = json.loads(latest[0]).get("recipe", {}).get("lyrics", {}).get("split_policy", "grouped") if latest else "grouped"
        library = make_library(config, store, policy) if len(lyrics) >= 3 else None
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=destination.parent) as temporary:
            root = Path(temporary) / "content"
            root.mkdir()
            database_name = config.character.id + ".sqlite"
            with closing(sqlite3.connect(root / database_name)) as target:
                store.db.backup(target)
                # Cache packing changes no logical job state, including historical plans.
                with target:
                    for job_id, state in target.execute("SELECT id,state FROM jobs").fetchall():
                        target.execute("UPDATE jobs SET state=? WHERE id=?",
                                       (encode_job_state(decode_job_state(state)), job_id))
                target.execute("VACUUM")
                # Frozen publications must not depend on writable WAL/SHM sidecars.
                if target.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                    raise ValueError("Snapshot could not switch to a self-contained journal mode")
                if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Snapshot database integrity failure")
                if target.execute("PRAGMA foreign_key_check").fetchall():
                    raise ValueError("Snapshot database foreign key failure")
            for row in store.db.execute("SELECT raw_path FROM versions"):
                original = (workspace / row[0]).resolve()
                if not original.is_relative_to(workspace / "raw") or not original.is_file():
                    raise ValueError("Missing or unsafe raw document path")
                path = root / original.relative_to(workspace)
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, path)
            for directory in ("exports", "reviews", "evaluation", "songs"):
                source = workspace / directory
                if source.exists():
                    if source.is_symlink():
                        raise ValueError("Snapshot assets must be inside the runtime workspace")
                    # JSON/JSONL/HTML are the exported assets; exclude logs, caches and symlinks.
                    for path in source.rglob("*"):
                        if (
                            path.is_file()
                            and not path.is_symlink()
                            and path.suffix in {".json", ".jsonl", ".html", ".yaml", ".txt", ".md"}
                        ):
                            if not path.resolve().is_relative_to(workspace):
                                raise ValueError("Snapshot asset escaped the runtime workspace")
                            target = root / path.relative_to(workspace)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, target)
            songs, imports = [], []
            for row in lyrics:
                doc, meta = row["document"], row["document"]["metadata"]
                filename = meta["source_filename"]
                if Path(filename).name != filename or "\\" in filename:
                    raise ValueError("Unsafe lyric filename")
                raw = (workspace / row["raw_path"]).read_bytes()
                if digest(raw) != meta["original_sha256"]:
                    raise ValueError("Lyric original hash mismatch")
                path = root / "lyrics/incoming" / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError("Conflicting lyric filenames")
                path.write_bytes(raw)
                song = {
                    "work_id": meta.get("work_id"),
                    "title": doc["title"],
                    "url": doc["url"],
                    "full_text": doc["text"],
                    "version_id": row["id"],
                    "text_status": "imported_from_user_file",
                    "source_filename": filename,
                    "lyrics_path": path.relative_to(root).as_posix(),
                    "original_sha256": digest(raw),
                    "input_origin": meta["input_origin"],
                    "lyricist": meta.get("lyricist"),
                    "license_status": meta.get("license_status"),
                }
                songs.append(song)
                imports.append(
                    {k: song[k] for k in ("version_id", "title", "url", "source_filename", "original_sha256")}
                )
            atomic_json(
                root / "songs/catalog.json",
                {
                    "metadata_only": False,
                    "songs": songs,
                    "downloaded_lyrics": len(songs),
                    "downloaded_by_agent": 0,
                    "created_at": now(),
                },
            )
            atomic_json(
                root / "lyrics/import.json",
                {
                    "character": config.character.id,
                    "songs": len(songs),
                    "input_origin": "user_supplied_files",
                    "versions": imports,
                },
            )
            if library:
                atomic_json(root / "lyrics/library.json", library)
            (root / "README.md").write_text(
                f"# {config.character.name}\n\nGenerated corpus snapshot. Full lyrics: songs/catalog.json. "
                "Training data and immutable provenance: exports/. Original source rights remain unchanged.\n",
                encoding="utf-8",
            )
            files = {
                p.relative_to(root).as_posix(): digest(p.read_bytes())
                for p in sorted(root.rglob("*"))
                if p.is_file()
            }
            current = store.db.execute(
                "SELECT id FROM builds WHERE character=? ORDER BY created_at DESC LIMIT 1",
                (config.character.id,),
            ).fetchone()
            manifest = {
                "name": config.character.name,
                "schema_version": 1,
                "database_schema_version": 2,
                "created_at": now(),
                "database": database_name,
                "database_integrity": "ok",
                "current_build_id": current[0] if current else None,
                "files": files,
            }
            atomic_json(root / "snapshot.json", manifest)
            root.rename(destination)
        return {"snapshot": str(destination), "files": len(files), "songs": len(songs)}
    finally:
        store.close()
