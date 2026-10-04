import sys

import pytest
import yaml

from persona_data.models import load_config


def test_virtualenv_python_path_is_not_dereferenced(tmp_path):
    executable = tmp_path / "env" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    try:
        executable.symlink_to(sys.executable)
    except OSError:
        pytest.skip("Host cannot create a symlink")
    config_path = tmp_path / "character.yaml"
    config_path.write_text(yaml.safe_dump({
        "character": {"id": "star", "name": "星灯"}, "sources": [],
        "generation": {"validation_python": "env/bin/python", "command": "env/bin/python"},
    }), encoding="utf-8")
    cfg = load_config(config_path)
    assert cfg.generation.validation_python == str(executable)
    assert cfg.generation.command == str(executable)
