"""Resolve archived workspace references without rewriting frozen evidence."""
import os
from pathlib import Path

MIGRATIONS = {
    "lab": "archive/lab",
    "saves": "artifacts/legacy-saves",
    "posttrain/workspace": "artifacts/legacy-posttrain",
    "persona-data": "archive/legacy-persona-data",
}


def history_path(root, relative=""):
    root = Path(root)
    base = root / "archive" / "lab"
    if not base.is_dir():
        base = root / "lab"  # Compatibility for an un-migrated standalone archive.
    return base / relative


def archived_reference(path):
    path = Path(path)
    if path.exists():
        return path
    # Find the workspace from the reference itself, not the current working directory.
    for root in path.parents:
        if not (root / "archive" / "migration").is_dir():
            continue
        relative = path.relative_to(root)
        for old, new in MIGRATIONS.items():
            try:
                tail = relative.relative_to(old)
            except ValueError:
                continue
            candidate = root / new / tail
            if candidate.exists():
                return candidate
    return path


def codex_command(root):
    configured = os.environ.get("PERSONA_CODEX_COMMAND")
    return configured or str(Path(root) / "persona-loom/workspace/runtime/0.160.0/codex.exe")
