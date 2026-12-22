"""Compare a V9 or V10 workbench export against the original tokenizer and supervision audit."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from lf_tools.data import normalize_record
from lf_tools.worker import encode_sft, tokenizer_bundle
from persona_data.models import digest


def verify(workspace, records, tokenizer, *, version="v9"):
    targets = {"v9": 301, "v10": 321}[version]
    root = workspace / f"hazel-curated-{version}"
    audit = {}
    for part in (f"core-{version}", f"scene-{version}"):
        encoding = json.loads((root / part / "audit.json").read_text(encoding="utf-8"))["encoding"]
        if set(audit).intersection(encoding):
            raise ValueError("两组有重复的监督目标")
        audit.update(encoding)
    bundle, args, template = tokenizer_bundle(
        {"base": {"path": str(tokenizer)}, "model": {"template": "qwen3", "enable_thinking": False}}
    )
    source = SimpleNamespace(format="messages", path=records, kind="recorded", split=None)
    seen = set()
    labels = longest = 0
    counts = Counter()
    for i, line in enumerate(records.read_text(encoding="utf-8").splitlines()):
        row = normalize_record(json.loads(line), source, i)
        sample = encode_sft(row, bundle, args, template)
        counts[row["split"]] += 1
        if row["split"] == "train":
            key = row["id"]
            if (
                key in seen
                or row["supervision"] != "last_assistant"
                or digest(sample) != audit.get(key, {}).get("tensor")
            ):
                raise ValueError(f"第 {i + 1} 行重复或编码、监督位置与 {version.upper()} 不符")
            seen.add(key)
            labels += sum(z != -100 for z in sample["labels"])
            longest = max(longest, len(sample["input_ids"]))
    if seen != set(audit) or longest > 1024 or counts != {"train": targets, "validation": 2}:
        raise ValueError(f"训练、验证记录的数量或长度不符合 {version.upper()}")
    print(f"通过 {len(seen)} 个训练目标，{labels} 个监督 token，最长 {longest} 个 token。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="仅加载本地分词器并核对原始监督位置")
    ap.add_argument("workspace", type=Path)
    ap.add_argument("records", type=Path, help="工作台导出的 records.jsonl")
    ap.add_argument("tokenizer", type=Path, help="本机原始 Qwen3 分词器目录")
    ap.add_argument("--version", choices=("v9", "v10"), default="v9")
    opts = ap.parse_args()
    verify(opts.workspace, opts.records, opts.tokenizer.resolve(strict=True), version=opts.version)
