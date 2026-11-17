"""Compare the dirty-workspace snapshot and historical assets without modifying them."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
inventory = json.loads((root/"workspace/migration-unified-v1/inventory.json").read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

missing, changed, moved = [], [], 0
for name, expected in inventory["files"].items():
    if name == "scripts/.write-check":
        continue  # Temporary permission probe, preserved in the snapshot but not project source.
    target = root/name
    if name.startswith("tool/src/persona_data/"):
        target = root/"src/persona_data"/name.removeprefix("tool/src/persona_data/")
        moved += 1
    if not target.is_file():
        missing.append(name)
    elif sha(target) != expected:
        changed.append(name)
assets_changed = [name for name, expected in inventory["assets"].items()
                  if not (root.parent/name).is_file() or sha(root.parent/name) != expected]
result = {"original_files":len(inventory["files"]),"relocated_source_files":moved,
          "missing_original_files":missing,"changed_original_files":changed,
          "historical_metadata_files":len(inventory["assets"]),"changed_historical_metadata":assets_changed}
path = root/"workspace/migration-unified-v1/verification.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(result,ensure_ascii=False))
assert not missing and not assets_changed
