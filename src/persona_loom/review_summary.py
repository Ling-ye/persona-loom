"""Summarize the workbench corpus receipts without changing them."""
from __future__ import annotations

import json
import re
from collections import Counter

from persona_data.loom.store import Store


def review_summary(root):
    """Count rejected candidates separately from invalid reviewer receipts."""
    result = {"accepted": 0, "rejected": 0, "protocol_failures": 0, "reasons": []}
    corpus = root / "corpus"
    if not (corpus / "loom.sqlite").is_file():
        if (root/"dataset-origin.json").is_file():
            path = root/"dialogues.jsonl"
            if not path.is_file():
                path = root/"pilot.jsonl"
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    result["accepted"] = sum(1 for line in stream if line.strip())
        return result

    reasons = Counter()
    with Store(corpus, read_only=True) as store:
        db = store.connection
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='objects'").fetchone():
            return result
        plans = {r[0]: (r[1], r[2]) for r in db.execute(
            "SELECT id, json_extract(payload, '$.split'), json_extract(payload, '$.run_fingerprint') "
            "FROM objects WHERE kind='plan'")}
        result["accepted"] = sum(row[0] in plans for row in db.execute("SELECT id FROM objects WHERE kind='accepted'"))

        for (payload,) in db.execute("SELECT payload FROM objects WHERE kind='attempt_outcome'"):
            outcome = json.loads(payload)
            plan = plans.get(outcome.get("plan_id"))
            if not plan or outcome.get("run_fingerprint") != plan[1] or outcome.get("status") != "rejected":
                continue
            result["rejected"] += 1
            add_reasons(reasons, plan[0], "候选拒收", outcome.get("reasons"), "审核未通过，回执未提供原因")

        for (payload,) in db.execute("SELECT payload FROM objects WHERE kind='review_protocol_failure'"):
            failure = json.loads(payload)
            plan_id, _, attempt = failure.get("record_id", "").partition(":run:")
            plan = plans.get(plan_id)
            if not plan or not plan[1] or attempt.split(":", 1)[0] != plan[1][:16]:
                continue
            result["protocol_failures"] += 1
            add_reasons(reasons, plan[0], "回执校验失败", failure.get("errors"), "回执未通过结构校验")

    split_name = {"train": "训练", "validation": "验证"}
    result["reasons"] = [[split_name.get(split, split), kind, reason, count]
                         for (split, kind, reason), count in
                         sorted(reasons.items(), key=lambda item: (-item[1], item[0]))]
    return result


def add_reasons(counts, split, kind, entries, fallback):
    # One candidate may repeat the same reason in several turns.
    unique = {re.sub(r"^turn:\d+:\s*", "", reason).strip() for reason in entries or []}
    for reason in (unique - {""}) or {fallback}:
        counts[split, kind, reason] += 1
