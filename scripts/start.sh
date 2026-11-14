#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv-app/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "请先运行 bash scripts/install.sh" >&2
  exit 1
fi
export GRADIO_ANALYTICS_ENABLED=False
exec "$PYTHON" -m persona_loom.cli serve "$@"
