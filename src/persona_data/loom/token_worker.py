"""Invoked by the local Factory Python; all model files must already exist."""
import hashlib
import json
import sys
from contextlib import redirect_stdout

from lf_tools.worker import encode_sft, tokenizer_bundle

bundle = None
for line in sys.stdin:
    request = json.loads(line)
    try:
        with redirect_stdout(sys.stderr):
            if bundle is None:
                bundle, args, template = tokenizer_bundle({"base": {"path": request["model"]},
                    "model": {"template": "qwen3_5", "enable_thinking": False}})
            encoded = [encode_sft({"id": str(i), "messages": messages, "supervision": "all_assistant"},
                                 bundle, args, template)
                       for i, messages in enumerate(request["conversations"])]
            result = {"texts": [len(bundle["tokenizer"].encode(s, add_special_tokens=False))
                                 for s in request["texts"]],
                      "conversations": [len(row["input_ids"]) for row in encoded],
                      "encoder": "llamafactory.SupervisedDatasetProcessor", "labels_verified": True}
            result["records"] = []
            for row in request.get("records", []):
                value = encode_sft(row, bundle, args, template)
                result["records"].append({"id": row["id"], "supervision": row["supervision"],
                    "tokens": len(value["input_ids"]), "supervised_tokens": sum(t != -100 for t in value["labels"]),
                    "encoded_sha256": hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(),
                    **({"input_policy": row["input_policy"], "student_system_mode": row["student_system_mode"],
                        "template_default_system": template.default_system,
                        "input_ids_sha256": hashlib.sha256(json.dumps(value["input_ids"]).encode()).hexdigest()}
                       if row.get("input_policy") else {})})
    except Exception as exc:
        result = {"error": type(exc).__name__ + ": " + str(exc)}
    print(json.dumps(result), flush=True)
