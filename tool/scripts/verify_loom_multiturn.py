"""Run with the Factory Python: verify real 4/12-turn labels and history inputs.

Fixtures are engineering probes, never persona training data or model scores.
"""
import argparse
from copy import deepcopy
from pathlib import Path

from datasets import load_from_disk
from lf_tools.artifacts import write_json, write_rows
from lf_tools.bridge import prepare
from lf_tools.worker import encode_sft, tokenizer_bundle


def fixture(turns, supervision):
    messages = [{"role": "system", "content": "标签验证：按照用户最新更正承接上下文。"}]
    changes = [
        ("我想周三画一只蓝色的鸟。", "记下了：周三，蓝色的鸟。"),
        ("改到周六，颜色改为绿色。", "更新成周六画绿色的鸟。"),
        ("先聊别的，我今天散步了。", "散步时看到了什么？"),
        ("回到刚才的计划，哪天画什么？", "周六画绿色的鸟。"),
    ]
    for index in range(turns):
        user, reply = changes[index % len(changes)]
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": reply}])
    return {"sample_id": f"engineering-{turns}-{supervision}", "split": "train",
            "supervision": supervision, "messages": messages}


def verify(model, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = [fixture(4, "all_assistant"), fixture(12, "all_assistant"), fixture(4, "last_assistant")]
    rows[2]["messages"][2]["content"] = "错误历史：周日画红色的鱼。"
    write_rows(output / "fixtures.jsonl", rows)
    report = prepare(output / "fixtures.jsonl", model, output / "tokenized", cutoff_len=4096)
    data = load_from_disk(str(output / "tokenized"))["train"]
    bundle, args, template = tokenizer_bundle({
        "base": {"path": str(model)}, "model": {"template": "qwen3_5", "enable_thinking": False}})
    checks = []
    for row, value, audit in zip(rows, data, report["rows"], strict=True):
        turns = (len(row["messages"]) - 1) // 2
        expected_targets = list(range(2, 2 * turns + 1, 2))
        if row["supervision"] == "last_assistant":
            expected_targets = expected_targets[-1:]
        if audit["supervised_message_indices"] != expected_targets:
            raise AssertionError("Assistant targets changed")
        encoded = encode_sft({**row, "id": row["sample_id"]}, bundle, args, template)
        if encoded["input_ids"] != value["input_ids"] or encoded["labels"] != value["labels"]:
            raise AssertionError("Saved training labels differ from verified Factory encoding")
        if row["supervision"] == "last_assistant":
            supervised = bundle["tokenizer"].decode([i for i in value["labels"] if i != -100])
            full_input = bundle["tokenizer"].decode(value["input_ids"])
            if "错误历史" not in full_input or "错误历史" in supervised or "周六画绿色的鸟" not in supervised:
                raise AssertionError("Repair history must stay in context but outside loss")
        checks.append({"turns": turns, "supervision": row["supervision"], "tokens": len(value["input_ids"]),
                       "supervised_message_indices": expected_targets})
    # Same final user/answer, different earlier user information must change the input.
    original = {**rows[2], "id": rows[2]["sample_id"]}
    changed = deepcopy(original)
    changed["messages"][3]["content"] = "改到周日，颜色改为黄色。"
    before = encode_sft(original, bundle, args, template)
    after = encode_sft(changed, bundle, args, template)
    if before["input_ids"] == after["input_ids"]:
        raise AssertionError("Earlier user context was discarded")
    if [x for x in before["labels"] if x != -100] != [x for x in after["labels"] if x != -100]:
        raise AssertionError("History-only edit changed the supervised repair target")
    # Added later turns must preserve the exact earlier encoded prefix.
    if data[1]["input_ids"][:len(data[0]["input_ids"])] != data[0]["input_ids"]:
        raise AssertionError("Later turns changed the earlier conversation prefix")
    result = {"passed": True, "scope": "encoding_only_not_model_ability", "rows": checks,
              "history_retained": True, "repair_history_masked": True,
              "earlier_prefix_preserved": True, "no_truncation": report["no_truncation"]}
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(verify(arguments.model, arguments.output))
