from copy import deepcopy

import pytest
from typer.testing import CliRunner

from persona_data.loom.character_finalize import (
    FINALIZATION_FILES, copy_immutable_tree, verify_finalization_inputs,
)
from persona_data.loom.cli import app


def binding():
    return {"inputs": {"recipe": "fixed"}, "factory_root": "/fixed/factory",
            "model": "/fixed/base", "dependencies": [["fixed", "1"]],
            "source": {"persona-loom/src/persona_data/loom/generation.py": "generation-v1",
                       "persona-loom/src/persona_data/loom/character_authorization.py": "old"}}


def test_finalization_accepts_only_export_side_source_changes():
    original = binding()
    current = deepcopy(original)
    current["source"]["persona-loom/src/persona_data/loom/character_authorization.py"] = "fixed"
    current["source"]["persona-loom/src/persona_data/loom/audit_replay.py"] = "new"
    changed = verify_finalization_inputs(original, current)
    assert len(changed) == 2 and set(changed) <= FINALIZATION_FILES
    assert original == binding()


@pytest.mark.parametrize("field", ["inputs", "model", "factory_root", "dependencies", "source"])
def test_finalization_rejects_changed_generation_or_runtime(field):
    original = binding()
    current = deepcopy(original)
    if field == "source":
        current[field]["persona-loom/src/persona_data/loom/generation.py"] = "changed"
    else:
        current[field] = {"changed": True}
    with pytest.raises(ValueError, match="generation|Generation"):
        verify_finalization_inputs(original, current)


def test_finalization_copy_is_immutable_and_resumable(tmp_path):
    source, target = tmp_path / "source", tmp_path / "copy"
    source.mkdir()
    (source / "original.txt").write_text("fixed")
    copy_immutable_tree(source, target)
    copy_immutable_tree(source, target)
    (target / "original.txt").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        copy_immutable_tree(source, target)
    assert (source / "original.txt").read_text() == "fixed"


def test_build_routes_finalize_without_preparation_or_generation(monkeypatch):
    from persona_data.loom.character_build import build_character
    seen = []
    monkeypatch.setattr("persona_data.loom.character_finalize.finalize_character",
                        lambda *args, **kwargs: seen.append((args, kwargs)) or {"finalized": True})
    monkeypatch.setattr("persona_data.loom.character_prepare.prepare_character",
                        lambda *a, **k: pytest.fail("Finalization must not prepare/generate"))
    result = build_character("workspace", "config", "recipe", "teacher", "factory", "model",
                             "new-output", "auth", "eval", finalize_from="old-output", until="release")
    assert result == {"finalized": True}
    assert seen[0][0][-1] == "old-output" and seen[0][1]["until"] == "release"


def test_cli_exposes_versioned_finalization_option():
    result = CliRunner().invoke(app, ["character-build", "--help"])
    assert result.exit_code == 0 and "finalize-from" in result.output


def test_reuse_finalization_flag_requires_completed_generation_route():
    from persona_data.loom.character_build import build_character
    with pytest.raises(ValueError, match="requires finalize-from"):
        build_character("workspace", "config", "recipe", "teacher", "factory", "model",
                        "output", "auth", "eval", reuse_finalization="prior")


def test_reuse_source_preserves_release_bytes_and_refuses_record_changes(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from persona_data.models import digest
    from persona_data.loom.store import write_json, write_rows
    from persona_data.loom.character_archive import seal_directory
    from persona_data.loom.character_finalize import reuse_completed_finalization
    source, target = tmp_path / "prior", tmp_path / "next"
    recipe = SimpleNamespace(model_dump=lambda: {"id": "frozen-recipe"})
    records = [{"id": "one", "messages": ["original"]}]
    binding = {"inputs": {"recipe": "frozen"}, "source": {}}
    for folder in (source / "snapshot", target / "snapshot"):
        folder.mkdir(parents=True)
        write_json(folder / "binding.json", binding)
        seal_directory(folder, "snapshot")
    origin = source / "generation-origin";origin.mkdir()
    write_json(origin / "binding.json", {"generation_recipe_sha256": digest(recipe.model_dump()),
        "records": {r["id"]: digest(r) for r in records}})
    seal_directory(origin, "origin")
    release = source / "release";release.mkdir()
    write_rows(release / "dialogues.jsonl", records);seal_directory(release, "release")
    monkeypatch.setattr("persona_data.loom.release.verify_release",
        lambda path: SimpleNamespace(complete=True, recipe_sha256=digest(recipe.model_dump())))
    reuse_completed_finalization(source, target, recipe, records)
    reuse_completed_finalization(source, target, recipe, records)
    assert (source / "release/dialogues.jsonl").read_bytes() == (target / "release/dialogues.jsonl").read_bytes()
    assert (target / "reuse-evidence/snapshot/manifest.json").exists()
    with pytest.raises(ValueError, match="different generation"):
        reuse_completed_finalization(source, target, recipe, [{"id": "one", "messages": ["changed"]}])
    (target / "release/dialogues.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        reuse_completed_finalization(source, target, recipe, records)
