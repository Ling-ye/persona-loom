"""Standalone model evaluation: no agent, retrieval, lyric injection, or suffix repair."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local merged checkpoint, not a LoRA adapter alone")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    prompts = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    cls = AutoModelForImageTextToText if getattr(model_config, "model_type", "") == "qwen3_5" else AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = cls.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
                                dtype="auto", device_map="auto")
    model.eval()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for prompt in prompts:
            rendered = tokenizer.apply_chat_template(
                prompt["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            response = tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            stream.write(json.dumps({"id": prompt["id"], "response": response}, ensure_ascii=False) + "\n")
            stream.flush()
    output.with_suffix(".run.json").write_text(json.dumps({
        "model": str(Path(args.model).resolve()), "prompts": str(Path(args.prompts).resolve()),
        "count": len(prompts), "max_new_tokens": args.max_new_tokens, "do_sample": False,
        "agent": False, "retrieval": False, "suffix_repair": False,
        "system_prompt_requests_singing": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
