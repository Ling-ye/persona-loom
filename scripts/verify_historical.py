"""Read-only historical baseline import and same-protocol GPU comparison."""
import json
import sys
from pathlib import Path

from lf_tools.artifacts import verify
from lf_tools.config import Bundle
from lf_tools.evaluation import evaluate, compare
from persona_loom.contracts import project_root
from persona_loom.service import Workbench
from persona_data.loom.store import write_json

root = Path(sys.argv[1]).resolve()
historical = json.loads((project_root()/"presets/legacy-factory/state/current-model.json").read_text())
preparation = json.loads((root/"preparation.json").read_text())
bundle = Bundle(preparation["bundle"])
output = root/"historical-baseline"
if not (output/"manifest.json").exists():
    evaluate(bundle,root/"protocol-heldout",output,
             adapter=project_root().parent/historical["adapter_path"],resume=output.exists(),regression=True)
verify(output)
if not (root/"historical-comparison").exists():
    compare(output,root/"evaluation-result",root/"historical-comparison")
write_json(root/"historical-import-verification.json", {
    "historical_version":historical["version"],"promotion_basis":historical["promotion_basis"],
    "original_reports_modified":False,"same_protocol_gpu_rerun":True,
    "independent_final_test":False,"current_usage_pointer_modified":False})
print("Historical baseline loaded, rerun and compared; original acceptance preserved.")
