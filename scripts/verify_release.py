"""Load the actual LoRA-only release folder with the model-card's Factory path."""
import json
import sys
from pathlib import Path
from lf_tools.config import Bundle
from lf_tools.native import verify_reload
from persona_data.loom.store import write_json
from persona_loom.publishing import package

root = Path(sys.argv[1]).resolve()
scores = json.loads((root/"evaluation-result/scores.json").read_text())
write_json(root/"evaluation-report.json",{"quality_passed":False,"gate":"Engineering smoke only; no semantic persona certification",
    "results":{"heldout":{"deterministic":scores,"semantic":{"passed":{},"cases":2}}}})
manifest = package(root)
prep = json.loads((root/"preparation.json").read_text())
output = root/"release-reload"
if not (output/"manifest.json").exists():
    verify_reload(Bundle(prep["bundle"]),output,adapter=root/"release")
print(json.dumps({"release_files":len(manifest["files"]),"real_package_reload":True,"uploaded":False}))
