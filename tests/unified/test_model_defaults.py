import json

from typer.testing import CliRunner

from persona_loom.cli import app
from persona_loom.service import Workbench


def test_model_default_is_bound_on_creation_and_never_rebinds_existing_runs(tmp_path):
    work = Workbench(tmp_path)
    spec = {"character": "A", "teacher_model": "teacher", "search_model": "search"}
    original = work.create({**spec, "model": "/models/4B"})
    path = work.settings.path.with_name("training.local.json")
    path.write_text(json.dumps({"model": "/models/9B"}))

    defaulted = work.create(spec)
    explicit = work.create({**spec, "model": "/models/explicit"})
    assert "model" not in spec
    assert work.store.get(defaulted)["spec"]["model"] == "/models/9B"
    assert work.store.get(explicit)["spec"]["model"] == "/models/explicit"

    path.write_text(json.dumps({"model": "/models/future"}))
    restarted = Workbench(tmp_path)
    child = restarted.revise(defaulted, {"epochs": 3})
    assert restarted.store.get(original)["spec"]["model"] == "/models/4B"
    assert restarted.store.get(defaulted)["spec"]["model"] == "/models/9B"
    assert restarted.store.get(child)["spec"]["model"] == "/models/9B"
    fresh = restarted.create({**spec, "model": ""})
    assert restarted.store.get(fresh)["spec"]["model"] == "/models/future"


def test_cli_uses_model_default_but_still_rejects_credentials_in_run_spec(tmp_path):
    home = tmp_path / "home"
    work = Workbench(home)
    work.settings.path.with_name("training.local.json").write_text(json.dumps({"model": "/models/9B"}))
    path = tmp_path / "spec.json"
    spec = {"character": "A", "teacher_model": "teacher", "search_model": "search"}
    path.write_text(json.dumps(spec))
    runner = CliRunner()
    result = runner.invoke(app, ["workflow", "create", str(path), "--home", str(home)])
    assert result.exit_code == 0, result.output
    assert work.store.get(result.stdout.strip())["spec"]["model"] == "/models/9B"

    path.write_text(json.dumps({**spec, "openai_api_key": "do-not-persist"}))
    rejected = runner.invoke(app, ["workflow", "create", str(path), "--home", str(home)])
    assert rejected.exit_code != 0
    assert len(work.store.list()) == 1
