"""Local checkpoint evaluation with actual generated history, no retries or lyric repair."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from persona_data import cross_topic  # noqa: E402


def hash_file(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in (".safetensors", ".bin", ".json", ".txt", ".model", ".jinja"):
            files[str(path.relative_to(directory))] = hash_file(path)
    if not any(p.endswith((".safetensors", ".bin")) for p in files):
        raise ValueError("Local checkpoint contains no model weights")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--condition", required=True, choices=["A", "B"])
    parser.add_argument("--model", required=True, help="Local merged checkpoint or base model with --adapter")
    parser.add_argument("--adapter", help="Optional local PEFT adapter, same in A and B")
    parser.add_argument("--output", required=True, help="New directory; existing runs cannot be overwritten")
    args = parser.parse_args(argv)
    protocol, _, _ = cross_topic.load_suite(args.suite, args.condition)
    if Path(args.output).exists():
        raise FileExistsError("Choose a new output directory; no retries/overwriting")
    model_path = Path(args.model).resolve()
    print("Hashing checkpoint identity before inference...", flush=True)
    model_files = fingerprint(model_path)
    adapter_files = fingerprint(Path(args.adapter).resolve()) if args.adapter else None
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(protocol["decode"]["seed"])
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    cls = AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    model = cls.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                dtype="auto", device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    config_text = getattr(model.config, "text_config", model.config)
    context_limit = getattr(config_text, "max_position_embeddings", None)
    execution = {"decode": protocol["decode"], "agent": False, "retrieval": False, "suffix_repair": False,
                 "model_fingerprint": cross_topic.digest({"model": model_files, "adapter": adapter_files}),
                 "model_files_sha256": model_files, "adapter_files_sha256": adapter_files,
                 "settings": {"infer_backend": "huggingface", "infer_dtype": str(model.dtype),
                              "template": "tokenizer.apply_chat_template", "enable_thinking": False,
                              "context_limit": context_limit},
                 "runner_sha256": hash_file(Path(__file__)),
                 "versions": {name: importlib.metadata.version(name) for name in
                              (["torch", "transformers", "accelerate", "peft"] if args.adapter else
                               ["torch", "transformers", "accelerate"])}}
    counter = 0

    def generate(system, history):
        nonlocal counter
        messages = [{"role": "system", "content": system}, *history]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        input_tokens = inputs["input_ids"].shape[1]
        if context_limit and input_tokens + protocol["decode"]["max_new_tokens"] > context_limit:
            raise ValueError("Context limit would be exceeded; history must not be silently truncated")
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=protocol["decode"]["max_new_tokens"],
                                       num_beams=1, repetition_penalty=1.0, pad_token_id=tokenizer.eos_token_id)
        tokens = generated[0, input_tokens:]
        eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        stopped = len(tokens) and int(tokens[-1]) in eos
        counter += 1
        print(f"{args.condition}: {counter}/{protocol['replies']} raw replies recorded", flush=True)
        return {"response": tokenizer.decode(tokens, skip_special_tokens=True),
                "finish_reason": "stop" if stopped else "length",
                "input_tokens": input_tokens, "output_tokens": len(tokens)}

    result = cross_topic.run_dialogues(args.suite, args.condition, generate, args.output, execution)
    print(f"Completed {result['count']} replies; semantic review remains pending.")


if __name__ == "__main__":
    main()
