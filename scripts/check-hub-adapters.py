"""Smoke-test downloaded Qwen3 LoRAs against their common base using identical decoding."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from lf_tools.artifacts import file_hash, gpu_lock, read_json, write_json
from persona_loom.contracts import assets_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    versions = []
    for tag in args.tags:
        receipt = read_json(args.release_dir / (tag + ".json"))
        model = receipt["model"]
        path = args.release_dir / "verified" / "model" / model["repo"].split("/")[1] / model["commit"]
        if any(file_hash(path / n) != h for n, h in model["files"].items()):
            raise ValueError(f"Downloaded adapter changed: {tag}")
        versions.append((tag, path, receipt["version"]["base"], model["commit"]))
    if any(v[2] != versions[0][2] for v in versions):
        raise ValueError("These releases require different base weights")
    if args.output.exists():
        raise ValueError("Choose a new output file")
    answers = {}
    with gpu_lock(assets_root() / "artifacts/gpu.lock"):
        model = AutoModelForCausalLM.from_pretrained(
            args.base, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
        for tag, path in [("base", args.base), *((v[0], v[1]) for v in versions)]:
            if tag != "base":
                if isinstance(model, PeftModel):
                    model.load_adapter(str(path), adapter_name=tag, local_files_only=True)
                else:
                    model = PeftModel.from_pretrained(model, str(path), adapter_name=tag, local_files_only=True)
                model.set_adapter(tag)
            model.eval()
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            answers[tag] = []
            for prompt in args.prompt:
                text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.inference_mode():
                    ids = model.generate(**inputs, do_sample=False, max_new_tokens=96, pad_token_id=tok.eos_token_id)
                reply = tok.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                if not reply:
                    raise ValueError(f"Empty response from {tag}")
                answers[tag].append(reply)
    write_json(args.output, {"base": versions[0][2], "commits": {v[0]: v[3] for v in versions},
                             "prompts": args.prompt, "answers": answers})


if __name__ == "__main__":
    main()
