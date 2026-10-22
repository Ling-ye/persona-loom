"""CPU inspection of native checkpoints; run with Factory's training Python."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def inspect_checkpoint(run, checkpoint):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llama-factory/project/src"))
    import torch
    from lf_tools.artifacts import digest, file_hash, read_json, verify
    from safetensors.torch import load_file

    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    receipt = read_json(run / "native-receipt.json")
    if digest(verify(receipt["prepared"])) != receipt["preparation_sha256"]:
        raise ValueError("Checkpoint preparation changed")
    request = read_json(run / "request.json")
    cfg = request["config"]
    prepared_request = read_json(Path(receipt["prepared"]) / "request.json")
    if (not checkpoint.is_relative_to(run / "adapter") or cfg.get("adapter_name_or_path")
            or cfg != prepared_request["config"] or Path(cfg["output_dir"]).resolve() != run / "adapter"):
        raise ValueError("Expected a checkpoint from this fresh-adapter experiment")
    state = read_json(checkpoint / "trainer_state.json")
    step = state["global_step"]
    if step < 1 or checkpoint.name != f"checkpoint-{step}":
        raise ValueError("Checkpoint step identity is invalid")
    if any(isinstance(v, (int, float)) and not math.isfinite(v) for row in state["log_history"] for v in row.values()):
        raise ValueError("Checkpoint metrics are not finite")
    adapter_cfg = read_json(checkpoint / "adapter_config.json")
    if (adapter_cfg["r"] != cfg["lora_rank"] or adapter_cfg["lora_alpha"] != cfg["lora_alpha"]
            or adapter_cfg["lora_dropout"] != cfg["lora_dropout"] or adapter_cfg.get("init_lora_weights") is not True
            or Path(adapter_cfg["base_model_name_or_path"]).resolve() != Path(cfg["model_name_or_path"]).resolve()):
        raise ValueError("Checkpoint adapter recipe differs from the bound fresh initialization")
    weights = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    if not weights or any(not torch.isfinite(v).all().item() for v in weights.values()):
        raise ValueError("Adapter tensors are missing or non-finite")
    b = [v for k, v in weights.items() if ".lora_B." in k]
    if not b or not any(torch.count_nonzero(v).item() for v in b):
        raise ValueError("Fresh zero-initialized LoRA B tensors show no actual update")
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer_steps = []
    for entry in optimizer["state"].values():
        for value in entry.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all().item():
                raise ValueError("Optimizer state contains non-finite values")
        if "step" in entry:
            optimizer_steps.append(int(entry["step"]))
    if not optimizer_steps or min(optimizer_steps) < 1 or max(optimizer_steps) != step:
        raise ValueError("Optimizer state does not confirm the recorded updates")
    scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    if scheduler.get("last_epoch") != step:
        raise ValueError("Scheduler and optimizer step counts differ")
    required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt")
    return {"checkpoint": str(checkpoint), "preparation_sha256": receipt["preparation_sha256"],
            "global_step": step, "epoch": state["epoch"], "finite": True, "lora_b_updated": True,
            "optimizer_step_range": [min(optimizer_steps), max(optimizer_steps)],
            "files": {name: file_hash(checkpoint / name) for name in required}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect_checkpoint(args.run, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != text:
        raise ValueError("Checkpoint verification receipt changed")
    args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
