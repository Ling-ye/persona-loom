"""The shipped fictional example must preview without an external model."""
import json
from pathlib import Path

from typer.testing import CliRunner

from persona_data import curriculum
from persona_data.cli import app


def test_packaged_demo_plan_does_not_construct_backend(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline preview must not construct a generation backend")

    monkeypatch.setattr(curriculum, "CodexCLI", forbidden)
    recipe = Path(__file__).parents[1] / "configs" / "curriculum-demo.yaml"
    output = tmp_path / "preview"
    result = CliRunner().invoke(app, ["curriculum", "--recipe", str(recipe), "--output", str(output), "--plan-only"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["target"] == 3 and summary["accepted"] == 0
    assert summary["training_ready"] is False
    plan = json.loads((output / "plan.json").read_text())
    assert len(plan["slots"]) == 3
    assert {s["split"] for s in plan["slots"]} == {"train", "validation"}
    assert not (output / "teacher_cache").exists()
