"""JSON-lines tokenizer worker, executed by the user's Transformers environment."""
import json
import sys

try:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
    for line in sys.stdin:
        try:
            conversations = json.loads(line)
            counts = [len(tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=False
            )) for messages in conversations]
            print(json.dumps({"counts": counts}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
except Exception as exc:
    print(json.dumps({"error": str(exc)}), flush=True)
