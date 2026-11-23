"""Resolve the workbench's base-model choices without changing version fingerprints."""

from collections import Counter
from pathlib import Path

from lf_tools.paths import recorded_path

from .version_tree import short_ids


def _reference(value, assets):
    path = Path(value).expanduser()
    if path.parts[:1] == ("models",) and ".." not in path.parts:
        alias = assets / path
        if alias.is_dir():
            return str(alias.resolve())
    if path.is_absolute() or path.is_dir():
        return str(recorded_path(path).resolve())
    return value


def base_choices(versions, configured, saved, *, assets):
    paths = {}
    aliases = {}
    for version in versions:
        base = version["base"]
        key = base["sha256"]
        path = base["path"]
        paths.setdefault(key, path)
        aliases.setdefault(_reference(path, assets), key)
    fingerprints = short_ids({"id": key} for key in paths)

    def find(value):
        if not value:
            return None
        if value in paths:
            return value
        if alias := aliases.get(_reference(value, assets)):
            return alias
        # Older dropdowns could persist the visible caption as the selection.
        caption, _, suffix = value.partition(" · ")
        candidates = []
        for key, path in paths.items():
            name = Path(path).name
            if caption == name and suffix in ("", name[:8], key[:8], fingerprints.get(key)):
                candidates.append(key)
        return candidates[0] if len(candidates) == 1 else None

    default = find(configured) or _reference(configured, assets)
    paths.setdefault(default, default)
    names = {key: Path(path).name or path for key, path in paths.items()}
    counts = Counter(names.values())
    choices = []
    for key, name in names.items():
        label = name if counts[name] == 1 else f"{name} · {fingerprints.get(key, paths[key])}"
        choices.append((label, key))
    return sorted(choices), find(saved) or default, paths
