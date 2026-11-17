import subprocess
from pathlib import Path

from .models import AdapterError


def validate_llamafactory(config, root):
    python = config.generation.validation_python
    if not python or not config.generation.tokenizer_path:
        raise AdapterError("missing_config", "Configure validation Python and local tokenizer")
    result = subprocess.run([
        python, str(Path(__file__).with_name("validate_lf.py")), str(root),
        config.generation.tokenizer_path, str(config.generation.max_tokens),
        config.generation.training_template or "qwen3_5_nothink",
    ], capture_output=True, text=True, timeout=300, check=False)
    (Path(root) / "llamafactory_validation.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise AdapterError("llamafactory_validation_failed", (result.stdout + result.stderr)[-2000:])
