"""One local chat inference with genuine conversation history and no role system prompt."""
import json
import sys
from pathlib import Path

from llamafactory.chat import ChatModel
from lf_tools.input_policy import assert_inference_input
from persona_data.loom.store import write_json


def main():
    root = Path(sys.argv[1])
    request = json.loads((root / "request.json").read_text())
    selected = request["model"]
    args = {"model_name_or_path":selected["base"]["path"], "adapter_name_or_path":selected["adapter"],
        "template":selected["base"]["template"], "enable_thinking":False, "infer_backend":"huggingface",
        "flash_attn":"sdpa"}
    if request.get("quantization_bit"):
        args.update(quantization_bit=request["quantization_bit"], quantization_method="bnb")
    model = ChatModel(args)
    assert_inference_input("empty", request["messages"], "", model.engine.template.default_system)
    response = model.chat(request["messages"], system="", max_new_tokens=384, do_sample=False)[0]
    write_json(root / "response.json", {"text":response.response_text, "system":"", "messages":request["messages"]})


if __name__ == "__main__":
    main()
