"""Verify a versioned data snapshot and restore it into an empty runtime workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path, PurePosixPath


def snapshot_path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts or "\\" in relative:
        raise ValueError(f"Unsafe snapshot path: {relative}")
    path = root.joinpath(*parts.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Snapshot path escapes its directory: {relative}")
    return path


def restore(snapshot: Path, destination: Path) -> dict:
    snapshot, destination = snapshot.resolve(), destination.resolve()
    if destination.is_relative_to(snapshot):
        raise ValueError("Choose a runtime destination outside the snapshot directory")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Destination must not exist or must be an empty directory")
    manifest = json.loads((snapshot / "snapshot.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported snapshot schema")
    files = manifest["files"]
    database_name = manifest["database"]
    if database_name not in files:
        raise ValueError("Database is missing from the snapshot manifest")
    for relative, expected in files.items():
        path = snapshot_path(snapshot, relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Snapshot checksum mismatch: {relative}")
    database = snapshot_path(snapshot, database_name)
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as source:
        if source.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Source database integrity check failed")
        if source.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Source database foreign key check failed")
        destination.mkdir(parents=True, exist_ok=True)
        for relative in files:
            if PurePosixPath(relative).parts[0] in {"raw", "lyrics", "songs", "evaluation", "reviews", "exports"}:
                target = destination.joinpath(*PurePosixPath(relative).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snapshot_path(snapshot, relative), target)
        with sqlite3.connect(destination / "corpus.sqlite") as target_db:
            source.backup(target_db)
            if target_db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Restored database integrity check failed")
    return {"workspace": str(destination), "database": str(destination / "corpus.sqlite"),
            "snapshot_name": manifest["name"], "verified_files": len(files),
            "current_build_id": manifest["current_build_id"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "Isekaijoucho")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = restore(args.snapshot, args.destination)
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        parser.exit(1, f"Restore failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
