"""Move owned code once; preserve the legacy import path with a relative link."""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
source = root / "tool/src/persona_data"
target = root / "src/persona_data"
assert source.absolute().is_relative_to(root)
assert target.absolute().is_relative_to(root)
assert (root / "workspace/migration-unified-v1/inventory.json").exists(), "Inventory first"
if not target.exists():
    shutil.move(str(source), str(target))
if not source.exists():
    source.symlink_to("../../src/persona_data", target_is_directory=True)
print("Owned Python packages now share src/; legacy imports remain linked.")
