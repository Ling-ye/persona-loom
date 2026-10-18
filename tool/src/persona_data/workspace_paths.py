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
    return Path(configured).expanduser().absolute() if configured else Path(root) / "llm-training-assets"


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
    for ancestor in path.parents:
        for root in (ancestor, ancestor / "llm-training"):
            assets = assets_root(root)
            previous_assets = root.parent / "llm-training-assets"
            if (assets / "archive/migration").is_dir() and path.is_relative_to(previous_assets):
                candidate = assets / path.relative_to(previous_assets)
                if candidate.exists():
                    return candidate
            for base in (assets, root):
                if not (base / "archive/migration").is_dir():
                    continue
                if not path.is_relative_to(root):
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
