# Copyright 2026. Licensed under the Apache License, Version 2.0.
from pathlib import Path

import pytest

from lf_tools import paths
from lf_tools.artifacts import read_json, read_rows, seal, verify, write_json, write_rows
from lf_tools.config import Bundle
from lf_tools.models import identify, identify_adapter


def asset_fixture(tmp_path, monkeypatch):
    workspace = tmp_path / "llm-training"
    workspace.mkdir()
    assets = workspace / "llm-training-assets"
    assets.mkdir()
    monkeypatch.setattr(paths, "workspace_root", lambda: workspace)
    monkeypatch.delenv("LLM_TRAINING_ASSETS", raising=False)
    return workspace, assets


def test_frozen_records_remain_verifiable_at_recorded_old_path(tmp_path, monkeypatch):
    workspace, assets = asset_fixture(tmp_path, monkeypatch)
    directory = assets / "artifacts/dataset"
    write_json(directory / "metadata.json", {"original_path": str(workspace / "models/base")})
    write_rows(directory / "records.jsonl", [{"id": "a"}])
    manifest = seal(directory, {"kind": "dataset"})
    old = workspace / "artifacts/dataset"
    assert verify(old) == manifest
    assert read_json(old / "metadata.json")["original_path"] == str(workspace / "models/base")
    assert read_rows(old / "records.jsonl") == [{"id": "a"}]
    assert not (workspace / "artifacts").exists()


def test_legacy_adapter_base_path_matches_relocated_base(tmp_path, monkeypatch):
    workspace, assets = asset_fixture(tmp_path, monkeypatch)
    base = assets / "models/base"
    write_json(base / "config.json", {"model_type": "test"})
    (base / "model.safetensors").write_bytes(b"base")
    adapter = assets / "artifacts/adapter"
    write_json(adapter / "adapter_config.json", {"base_model_name_or_path": str(workspace / "models/base")})
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    assert identify_adapter(adapter, identify(base))["path"] == str(adapter)
    write_json(adapter / "adapter_config.json", {"base_model_name_or_path": str(workspace / "models/other")})
    with pytest.raises(ValueError, match="base path"):
        identify_adapter(adapter, identify(base))


def test_paths_outside_workspace_are_not_remapped(tmp_path, monkeypatch):
    workspace, assets = asset_fixture(tmp_path, monkeypatch)
    other = tmp_path / "unrelated/models/missing"
    assert paths.recorded_path(other) == other
    existing = workspace / "file"
    existing.write_text("keep")
    assert paths.recorded_path(existing) == existing
    assert paths.recorded_path(workspace / "posttrain/workspace/run") == assets / "artifacts/legacy-posttrain/run"


def test_active_configs_use_workspace_assets():
    # These are historical configuration snapshots after unification, not active
    # bundles to resolve relative to a different source tree. New bundle paths are
    # tested in tests/unified/test_training.py.
    import yaml
    project = Path(__file__).resolve().parents[2] / "presets/legacy-factory"
    config = yaml.safe_load((project / "configs/runtime.yaml").read_text())
    assert "llm-training-assets" in config["gpu_lock"]
    assert (project / "state/current-model.json").is_file()


def test_previous_sibling_paths_resolve_without_editing_frozen_metadata(tmp_path, monkeypatch):
    workspace, assets = asset_fixture(tmp_path, monkeypatch)
    old = workspace.parent / "llm-training-assets/artifacts/run"
    target = assets / "artifacts/run"
    write_json(target / "binding.json", {"output": str(old)})
    manifest = seal(target, {"kind": "historical"})
    assert verify(old) == manifest
    assert read_json(old / "binding.json")["output"] == str(old)
    assert not (workspace.parent / "llm-training-assets").exists()


def test_custom_asset_root_remains_supported(tmp_path, monkeypatch):
    workspace, _ = asset_fixture(tmp_path, monkeypatch)
    custom = tmp_path / "custom-assets"
    monkeypatch.setenv("LLM_TRAINING_ASSETS", str(custom))
    assert paths.assets_root() == custom
    assert paths.recorded_path(workspace / "models/base") == custom / "models/base"
