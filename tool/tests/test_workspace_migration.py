import json

import pytest

from persona_data import factory_supervision
from persona_data.workspace_paths import archived_reference, codex_command, history_path


def test_archived_reference_preserves_original_record(tmp_path):
    (tmp_path / "archive/migration").mkdir(parents=True)
    target = tmp_path / "archive/lab/record.json"
    target.parent.mkdir()
    target.write_text('{"original": true}')
    old = tmp_path / "lab/record.json"
    assert archived_reference(old) == target
    assert not old.exists()
    assert history_path(tmp_path, "record.json") == target


def test_existing_reference_and_unrelated_path_not_redirected(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("{}")
    assert archived_reference(path) == path
    assert archived_reference(tmp_path / "missing") == tmp_path / "missing"


def test_optional_factory_bridge_requires_explicit_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PERSONA_FACTORY_PYTHON", raising=False)
    with pytest.raises(ValueError, match="factory-python"):
        factory_supervision.prepare(tmp_path / "records", tmp_path / "model", tmp_path / "tokens")


def test_factory_bridge_delegates_without_loading_training_packages(tmp_path, monkeypatch):
    output = tmp_path / "tokens"
    python = tmp_path / "factory/.venv/bin/python"
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"]
        (tmp_path / "tokens-validation.json").write_text(json.dumps({"passed": True}))
    monkeypatch.setattr(factory_supervision.subprocess, "run", run)
    assert factory_supervision.prepare(tmp_path / "records", tmp_path / "model", output,
                                       factory_python=python)["passed"]
    assert calls[0][:3] == [str(python), "-m", "lf_tools.bridge"]
    assert (tmp_path / "tokens-bridge.log").exists()


def test_backend_path_can_be_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONA_CODEX_COMMAND", "/configured/codex")
    assert codex_command(tmp_path) == "/configured/codex"
    monkeypatch.delenv("PERSONA_CODEX_COMMAND")
    assert "persona-loom/workspace/runtime" in codex_command(tmp_path)


def test_packaged_configs_write_to_repository_workspace():
    from pathlib import Path
    from persona_data.models import load_config
    tool = Path(__file__).resolve().parents[1]
    for name in ("isekaijoucho", "isekaijoucho-v3", "isekaijoucho-v4", "isekaijoucho-v5",
                 "isekaijoucho-general", "person-demo"):
        config = load_config(tool / "configs" / (name + ".yaml"))
        assert Path(config.workspace).is_relative_to(tool.parent / "workspace")


def test_historical_references_follow_workspace_asset_root(tmp_path, monkeypatch):
    workspace = tmp_path / "llm-training"
    workspace.mkdir()
    external = workspace / "llm-training-assets"
    (external / "archive/migration").mkdir(parents=True)
    target = external / "archive/lab/source.json"
    target.parent.mkdir()
    target.write_text('{"frozen": true}')
    monkeypatch.delenv("LLM_TRAINING_ASSETS", raising=False)
    assert archived_reference(workspace / "lab/source.json") == target
    assert archived_reference(workspace / "archive/lab/source.json") == target
    assert history_path(workspace, "source.json") == target
    assert archived_reference(workspace.parent / "llm-training-assets/archive/lab/source.json") == target
    assert not (workspace / "archive").exists()


def test_custom_asset_root_is_respected(tmp_path, monkeypatch):
    workspace = tmp_path / "llm-training"
    workspace.mkdir()
    external = tmp_path / "external"
    (external / "archive/migration").mkdir(parents=True)
    source = external / "archive/lab/source.json"
    source.parent.mkdir()
    source.write_text("{}")
    monkeypatch.setenv("LLM_TRAINING_ASSETS", str(external))
    assert history_path(workspace, "source.json") == source
    assert archived_reference(workspace / "lab/source.json") == source
