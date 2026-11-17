"""Optional subprocess adapter; all training/tokenization code belongs to Factory."""
import json
import os
import subprocess
from pathlib import Path


def prepare(records_path, model_path, output, cutoff_len=2048, template_name="qwen3_5",
            factory_python=None):
    python = factory_python or os.environ.get("PERSONA_FACTORY_PYTHON")
    if not python:
        raise ValueError("Set --factory-python or PERSONA_FACTORY_PYTHON to the isolated training Python")
    # abspath preserves the virtualenv entrypoint; resolving the symlink selects system Python.
    python = os.path.abspath(os.path.expanduser(str(python)))
    output = Path(output).absolute()
    if output.exists():
        raise ValueError("Use a new tokenized output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        python, "-m", "lf_tools.bridge", "--records", str(Path(records_path).resolve()),
        "--model", str(Path(model_path).resolve()), "--output", str(output),
        "--cutoff-len", str(cutoff_len), "--template", template_name,
    ]
    log = output.parent / (output.name + "-bridge.log")
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return json.loads((output.parent / (output.name + "-validation.json")).read_text(encoding="utf-8"))
