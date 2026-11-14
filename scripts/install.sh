#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -c 'import sys; assert sys.version_info[:2] == (3,12), "固定环境需要 Python 3.12（推荐 Ubuntu 24.04）"'
python3 -m venv "$ROOT/.venv-app"
"$ROOT/.venv-app/bin/python" -m pip install --upgrade pip
"$ROOT/.venv-app/bin/python" -m pip install -c "$ROOT/environments/app.lock.txt" -e "$ROOT[web]"
if [[ "${1:-}" == "--training" ]]; then
  FACTORY="${LLAMA_FACTORY_ROOT:-$ROOT/../llama-factory}"
  PIN=100e9a42c6c09f8f7849b70d60f3da445fb2024b
  if [[ ! -d "$FACTORY/.git" ]]; then
    git clone https://github.com/hiyouga/LLaMA-Factory.git "$FACTORY"
    git -C "$FACTORY" checkout --detach "$PIN"
  else
    git -C "$FACTORY" diff --exit-code "$PIN" -- src/llamafactory
  fi
  if ! command -v nvidia-smi >/dev/null; then
    echo "NVIDIA 驱动不可用；安装驱动后重新运行 --training。" >&2
    exit 1
  fi
  python3 -m venv "$FACTORY/.venv"
  "$FACTORY/.venv/bin/python" -m pip install --upgrade pip
  "$FACTORY/.venv/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r "$ROOT/environments/training.lock.txt"
  "$FACTORY/.venv/bin/python" -m pip install --no-deps -e "$FACTORY"
fi
echo "安装完成。运行 bash scripts/start.sh 打开本地面板。"
