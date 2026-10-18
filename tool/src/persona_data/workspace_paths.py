"""Resolve archived workspace references without rewriting frozen evidence."""
import os
from pathlib import Path

MIGRATIONS = {
    "persona-data/workspace/runtime": "runtime",
    "models": "models",
    "artifacts": "artifacts",
    "archive": "archive",
    "lab": "archive/lab",
    "saves": "artifacts/legacy-saves",
    "posttrain/workspace": "artifacts/legacy-posttrain",
    "persona-data": "archive/legacy-persona-data",
}


def assets_root(root):
    configured = os.environ.get("LLM_TRAINING_ASSETS")
    return Path(configured).expanduser().absolute() if configured else Path(root).parent / "llm-training-assets"


def history_path(root, relative=""):
    root = Path(root)
    for base in (assets_root(root) / "archive/lab", root / "archive/lab", root / "lab"):
        if base.is_dir():
            return base / relative
    return root / "lab" / relative


def archived_reference(path):
    path = Path(os.path.abspath(Path(path).expanduser()))
    if path.exists():
        return path
    for root in path.parents:
        external = assets_root(root)
        for base in (external, root):
            if not (base / "archive/migration").is_dir():
                continue
            relative = path.relative_to(root)
            for old, new in MIGRATIONS.items():
                try:
                    tail = relative.relative_to(old)
                except ValueError:
                    continue
                candidate = (root / "persona-loom/workspace/runtime" if new == "runtime" else base / new) / tail
                if candidate.exists():
                    return candidate
    return path


def codex_command(root):
    configured = os.environ.get("PERSONA_CODEX_COMMAND")
    return configured or str(Path(root) / "persona-loom/workspace/runtime/0.160.0/codex.exe")
