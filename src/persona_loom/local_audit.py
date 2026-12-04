"""Run a private structured audit in the training runtime using a local, unadapted base model."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from pydantic import Field, create_model

from lf_tools.artifacts import gpu_lock
from lf_tools.models import identify
from persona_data.loom.store import write_json
from persona_data.models import digest

from .contracts import Strict


class TaskComparison(Strict):
    first_quote: str = Field(min_length=1, description="材料甲中与目的相关的一段连续用户原文。")
    second_quote: str = Field(min_length=1, description="材料乙中与目的相关的一段连续用户原文。")
    first_result: str = Field(min_length=1, description="仅依据甲，写出甲所需的具体作答操作与交付。")
    second_result: str = Field(min_length=1, description="仅依据乙，写出乙所需的具体作答操作与交付。")
    relation: Literal["same_task", "distinct_task"]
    reason: str = Field(min_length=1)


class IndexedComparison(Strict):
    first_result: str = Field(min_length=1)
    second_result: str = Field(min_length=1)
    relation: Literal["same_task", "distinct_task"]
    reason: str = Field(min_length=1)


class DuplicateVerification(Strict):
    first_required_content: str = Field(min_length=1)
    second_required_content: str = Field(min_length=1)
    same_underlying_task: bool = Field(description="需要同一种具体操作并给出实质相同的内容，或只替换表面参数。")
    reason: str = Field(min_length=1, description="逐项核对两边的实质要求，并解释替换原答案是否能满足对方。")


class LocalAudit:
    def __init__(self, bundle, base, template, directory):
        self.bundle = bundle
        self.base = Path(base).resolve(strict=True)
        self.template = template
        self.directory = directory
        self.identity = {"backend": "local_base", "model": str(self.base), "base_sha256": identify(self.base)["sha256"],
                         "template": template, "adapter": None, "quantization_bits": 4, "do_sample": False}
        self.last_receipt = {}

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.stack.enter_context(gpu_lock(self.bundle.runtime.gpu_lock))
            self.directory.mkdir(parents=True, exist_ok=True)
            log = self.stack.enter_context((self.directory / "local-model.log").open("a", encoding="utf-8"))
            env = os.environ.copy()
            for key in ("OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                env.pop(key, None)
            env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                       WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false",
                       PYTORCH_ALLOC_CONF="expandable_segments:True")
            env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[1]),
                                                 str(self.bundle.runtime.factory_root / "src")))
            self.process = subprocess.Popen(
                [str(self.bundle.runtime.training_python), "-m", "persona_loom.local_audit", str(self.base), self.template],
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8")
            self.stack.callback(self.close)
        except BaseException:
            self.stack.close()
            raise
        return self

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=30)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.terminate()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def __exit__(self, *error):
        self.stack.close()

    def generate(self, instruction, schema):
        shape = schema.model_json_schema()
        key = digest([self.identity, instruction, shape])
        self.last_receipt = {"request": key}
        path = self.directory / "receipts" / (key + ".json")
        if path.is_file():
            return schema.model_validate(json.loads(path.read_bytes())["result"])
        prompt = instruction + "\n只输出 JSON 对象。必须遵守以下 JSON Schema，理由用一句简短中文。\n" + json.dumps(shape, ensure_ascii=False)
        for attempt in range(3):
            self.process.stdin.write(json.dumps({"prompt": prompt, "max_new_tokens": 3500 if shape["title"] == "Reviews" else 1800}, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"本地审核进程退出，详见 {self.directory / 'local-model.log'}")
            reply = json.loads(line).strip()
            try:
                start = reply.index("{")
                value, _ = json.JSONDecoder().raw_decode(reply[start:])
                result = schema.model_validate(value)
            except (TypeError, ValueError) as exc:
                write_json(self.directory / "receipts" / f"{key}-invalid-{attempt}.json", {"response": reply, "reason": str(exc)})
                prompt += "\n上次输出未通过结构校验，请更正：" + str(exc)[:350]
                continue
            write_json(path, {"request": key, "model": self.identity, "schema": shape["title"],
                              "instruction": instruction, "result": result.model_dump()})
            return result
        raise ValueError("本地审核模型未给出有效结构，已保留三次原始回执。")

    def call(self, purpose, instruction, data, schema):
        if purpose == "independent_semantic_overlap":
            first = [data["proposal"]["opening"], *data["proposal"]["development"]]
            comparisons, receipts = [], []
            for row in data["protected"]:
                item = self.compare_tasks(instruction, first, row["users"])
                pair_calls = [self.last_receipt["request"]]
                if item.relation == "same_task":
                    confirmation = self.generate(
                        instruction + "\n独立复核一项疑似重复。读完甲乙各自的全部消息，先分别说清合格答复必须包含什么。"
                        "如有相同的具体子任务也请指出。仅仅都要陪笑、关心、做算术、拒绝猜测，不能判定同题。"
                        "比对双方要求的交付、已给的依据和实际操作。仅换名称数字重做同一道题仍应判重复。\n"
                        + json.dumps({"甲": first, "乙": row["users"]}, ensure_ascii=False), DuplicateVerification)
                    pair_calls.append(self.last_receipt["request"])
                    item = item.model_copy(update={"relation": "same_task" if confirmation.same_underlying_task else "distinct_task",
                                                   "reason": confirmation.reason})
                comparisons.append({"index": row["index"], "relation": item.relation, "reason": item.reason})
                receipts.extend(pair_calls)
            return schema(comparisons=comparisons), digest(receipts), digest(instruction)
        result = self.generate(instruction + "\n" + json.dumps(data, ensure_ascii=False), schema)
        key = self.last_receipt["request"]
        return result, key, digest([purpose, instruction])

    def compare_tasks(self, instruction, first, second):
        prompt = (instruction + "\n这里只比较甲乙两份独立的任务。不要把乙的道具、数字、细节或诉求安到甲上。"
                  "各摘录一句用户实际说的话，分别说明两人需要交付什么。换皮重做同一题属于同题；"
                  "共用关心、算术或拒绝猜测等能力本身不足以判定同题。\n"
                  + json.dumps({"材料甲": first, "材料乙": second}, ensure_ascii=False))
        for _ in range(3):
            item = self.generate(prompt, TaskComparison)
            if (item.first_quote.strip() and item.second_quote.strip()
                    and any(item.first_quote in t for t in first) and any(item.second_quote in t for t in second)):
                return item
            prompt += " 上次引文无法定位。分别逐字复制甲、乙中一小段连续原文，保留标点，不要概括或对调。"
        # Sometimes a judge paraphrases a correct quote. Bind the verdict to actual, numbered
        # user turns instead, retaining all earlier responses and their unverifiable quotes.
        schema = create_model("TurnBoundTaskComparison", __base__=IndexedComparison,
                              first_turn=(int, Field(ge=0, lt=len(first), description="甲中支撑判断的用户回合下标。")),
                              second_turn=(int, Field(ge=0, lt=len(second), description="乙中支撑判断的用户回合下标。")))
        indexed = self.generate(instruction + "\n分别比较甲、乙各自需要的结果。用各自从0开始的用户回合编号引用原文。\n"
                                + json.dumps({"甲": dict(enumerate(first)), "乙": dict(enumerate(second))},
                                             ensure_ascii=False), schema)
        return TaskComparison(first_quote=first[indexed.first_turn], second_quote=second[indexed.second_turn],
                              **indexed.model_dump(exclude={"first_turn", "second_turn"}))


def worker():
    # LLaMA Factory and its dependencies can print startup messages to stdout.
    # Reserve the original descriptor for JSON replies before importing them.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from llamafactory.chat import ChatModel

    model = ChatModel({"model_name_or_path": sys.argv[1], "template": sys.argv[2], "enable_thinking": False,
                       "infer_backend": "huggingface", "infer_dtype": "bfloat16", "flash_attn": "sdpa",
                       "quantization_bit": 4, "quantization_method": "bnb"})
    for line in sys.stdin:
        request = json.loads(line)
        result = model.chat([{"role": "user", "content": request["prompt"]}], system="", do_sample=False,
                            max_new_tokens=request["max_new_tokens"])[0].response_text
        output.write(json.dumps(result, ensure_ascii=False) + "\n")
        output.flush()


if __name__ == "__main__":
    worker()
