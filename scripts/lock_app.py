"""Record package versions, excluding editable and local packages or credentials."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lines = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
pins = sorted(line for line in lines if "==" in line and " @ " not in line
              and not line.startswith(("persona-", "lf-tools", "llamafactory", "#", "-e")))
(root / "environments/app.lock.txt").write_text("\n".join(pins) + "\n")
print(f"Recorded {len(pins)} package pins")
