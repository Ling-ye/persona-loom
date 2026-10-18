"""Invoked by the local Factory Python; all model files must already exist."""
import json
import sys

from transformers import AutoTokenizer

request = json.load(sys.stdin)
tokenizer = AutoTokenizer.from_pretrained(request["model"], local_files_only=True, trust_remote_code=False)
result = {
    "texts": [len(tokenizer.encode(s, add_special_tokens=False)) for s in request["texts"]],
    "conversations": [len(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=False))
        for messages in request["conversations"]],
}
print(json.dumps(result), flush=True)
