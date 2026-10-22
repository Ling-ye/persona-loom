"""Use the actual training environment to check finite weights and resumable state."""
import subprocess
from pathlib import Path

import pytest


def test_cpu_checkpoint_rejects_unupdated_nonfinite_and_incomplete_states(tmp_path):
    root = Path(__file__).resolve().parents[2]
    python = root.parent / "llama-factory/.venv/bin/python"
    if not python.is_file():
        pytest.skip("Factory training Python is not available")
    source = r'''
import importlib.util
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file
root, temp = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("checkpoint_check", root / "tool/scripts/verify_pilot_checkpoint.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.path.insert(0, str(root.parent / "llama-factory/project/src"))
from lf_tools.artifacts import digest, seal, write_json
run, prepared = temp / "run", temp / "prepared"
checkpoint = run / "adapter/checkpoint-7"
checkpoint.mkdir(parents=True)
prepared.mkdir()
cfg = {"model_name_or_path":str(temp / "TEST MODEL"), "output_dir":str(run / "adapter"),
       "lora_rank":16, "lora_alpha":32, "lora_dropout":0.05}
write_json(prepared / "request.json", {"config":cfg})
seal(prepared,{"kind":"TEST PREPARATION"})
manifest = json.loads((prepared / "manifest.json").read_text())
write_json(run / "native-receipt.json", {"prepared":str(prepared),"preparation_sha256":digest(manifest)})
write_json(run / "request.json", {"config":cfg})
write_json(checkpoint / "adapter_config.json", {"base_model_name_or_path":cfg["model_name_or_path"],
    "r":16,"lora_alpha":32,"lora_dropout":0.05,"init_lora_weights":True})
write_json(checkpoint / "trainer_state.json", {"epoch":1.0,"global_step":7,"log_history":[{"loss":1.2}]})
torch.save({"state":{0:{"step":torch.tensor(7.),"exp_avg":torch.ones(2)}},"param_groups":[]}, checkpoint / "optimizer.pt")
torch.save({"last_epoch":7}, checkpoint / "scheduler.pt")
weights = {"TEST.lora_A.weight":torch.ones(2,2),"TEST.lora_B.weight":torch.ones(2,2)}
save_file(weights,str(checkpoint / "adapter_model.safetensors"))
assert module.inspect_checkpoint(run,checkpoint)["lora_b_updated"]
def rejected():
    try:
        module.inspect_checkpoint(run,checkpoint)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("Invalid checkpoint passed")
weights["TEST.lora_B.weight"].zero_()
save_file(weights,str(checkpoint / "adapter_model.safetensors"))
rejected()
weights["TEST.lora_B.weight"].fill_(float("nan"))
save_file(weights,str(checkpoint / "adapter_model.safetensors"))
rejected()
weights["TEST.lora_B.weight"].fill_(1)
save_file(weights,str(checkpoint / "adapter_model.safetensors"))
torch.save({"last_epoch":6},checkpoint / "scheduler.pt")
rejected()
torch.save({"last_epoch":7},checkpoint / "scheduler.pt")
(checkpoint / "optimizer.pt").unlink()
rejected()
print("CPU checkpoint checks passed")
'''
    result = subprocess.run([str(python), "-c", source, str(root), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CPU checkpoint checks passed" in result.stdout
