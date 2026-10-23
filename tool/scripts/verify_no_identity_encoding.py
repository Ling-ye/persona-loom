"""Factory CPU tokenizer check; engineering fixtures never become training data."""
import argparse
from copy import deepcopy
from pathlib import Path

from datasets import load_from_disk
from lf_tools.artifacts import digest, write_json, write_rows
from lf_tools.bridge import prepare
from lf_tools.worker import encode_sft, tokenizer_bundle
from verify_loom_multiturn import fixture

from persona_data.loom.context import render
from persona_data.loom.contracts import AgentContext, Memory


def verify(model, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for contextual in (False, True):
        context = AgentContext(memories=[Memory(id="appointment", text="用户把计划更新为周六。")]) if (
            contextual) else AgentContext()
        system = render(context, mode="context_only")
        for turns, supervision in ((4, "all_assistant"), (12, "all_assistant"), (4, "last_assistant")):
            row = fixture(turns, supervision)
            row["messages"] = ([system.model_dump()] if system else []) + row["messages"][1:]
            row.update(input_policy="no_identity_v1", student_system_mode="context_only" if system else "empty",
                       student_context=context.model_dump(mode="json"))
            row["sample_id"] += "-context" if contextual else "-empty"
            if supervision == "last_assistant":
                row["messages"][2 if contextual else 1]["content"] = "错误历史：周日画红色的鱼。"
            rows.append(row)
    write_rows(output / "fixtures.jsonl", rows)
    report = prepare(output / "fixtures.jsonl", model, output / "tokenized", cutoff_len=4096)
    saved = load_from_disk(str(output / "tokenized"))["train"]
    bundle, args, template = tokenizer_bundle({"base": {"path": str(model)},
        "model": {"template": "qwen3_5", "enable_thinking": False}})
    checks, input_audits = [], []
    for row, actual, audit in zip(rows, saved, report["rows"], strict=True):
        encoded = encode_sft({**row, "id": row["sample_id"]}, bundle, args, template)
        assert encoded["input_ids"] == actual["input_ids"] and encoded["labels"] == actual["labels"]
        text = bundle["tokenizer"].decode(actual["input_ids"], skip_special_tokens=False)
        labels = bundle["tokenizer"].decode([t for t in actual["labels"] if t != -100], skip_special_tokens=False)
        contextual = row["student_system_mode"] == "context_only"
        assert ("<|im_start|>system" in text) == contextual
        assert "你是ヰ世界情緒" not in text and not template.default_system
        if contextual:
            assert "用户把计划更新为周六" in text and "用户把计划更新为周六" not in labels
        if row["supervision"] == "last_assistant":
            assert "错误历史" in text and "错误历史" not in labels and "周六画绿色的鸟" in labels
        offset = int(contextual)
        targets = [i for i in range(offset + 1, len(row["messages"]), 2)]
        if row["supervision"] == "last_assistant":
            targets = targets[-1:]
        assert audit["supervised_message_indices"] == targets
        checks.append({"id": row["sample_id"], "mode": row["student_system_mode"],
                       "tokens": len(actual["input_ids"]), "supervised_message_indices": targets})
        input_audits.append({"id": row["sample_id"], "rendered_input": text,
                             "input_ids_sha256": digest(actual["input_ids"]), "supervised_text": labels})
    for begin in (0, 3):
        assert saved[begin + 1]["input_ids"][:len(saved[begin]["input_ids"])] == saved[begin]["input_ids"]
    # The encoder must reject defaults even if the explicit context would override them.
    injected = deepcopy(template)
    injected.default_system = "你是ヰ世界情緒"
    try:
        encode_sft({**rows[0], "id": rows[0]["sample_id"]}, bundle, args, injected)
    except ValueError as exc:
        assert "default system" in str(exc)
    else:
        raise AssertionError("Hidden template identity was accepted")
    write_rows(output / "actual-inputs.jsonl", input_audits)
    result = {"passed": True, "scope": "encoding_only_not_model_ability", "rows": checks,
              "no_hidden_system": True, "context_preserved": True, "all_and_last_targets_verified": True,
              "earlier_prefix_preserved": True, "injected_default_rejected": True, "no_truncation": True}
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(verify(args.model, args.output))
