"""Count literal markers in supervised text replies of a PersonaLoom SFT export."""
import argparse
import json
from collections import Counter
from pathlib import Path


def profile(path, markers):
    splits = {}
    openings = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record["messages"]
            split = record["split"]
            counts = splits.setdefault(split, {"records": 0, "assistant_targets": 0, "function_targets": 0,
                                               "markers": {term: Counter() for term in markers}})
            openings.setdefault(split, set()).add(next(m["content"] for m in messages if m["role"] == "user"))
            supervision = record["supervision"]
            if supervision not in {"all_assistant", "last_assistant"}:
                raise ValueError(f"Unknown supervision at row {line_number}: {supervision}")
            indices = [i for i, m in enumerate(messages) if m["role"] in {"assistant", "function"}]
            if not indices:
                raise ValueError(f"No assistant or function target at row {line_number}")
            counts["records"] += 1
            for i in (indices[-1:] if supervision == "last_assistant" else indices):
                if messages[i]["role"] == "function":
                    counts["function_targets"] += 1
                    continue
                counts["assistant_targets"] += 1
                users = [m["content"] for m in messages[:i] if m["role"] == "user"]
                for term in markers:
                    frequency = counts["markers"][term]
                    in_target = term in messages[i]["content"]
                    frequency["target_contains"] += in_target
                    frequency["target_and_latest_user_contain"] += in_target and term in users[-1]
                    frequency["target_without_prior_user_mention"] += in_target and not any(term in u for u in users)
    for split, values in openings.items():
        lengths = list(map(len, values))
        splits[split]["distinct_openings"] = len(lengths)
        splits[split]["opening_chars_min_max"] = [min(lengths), max(lengths)]
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Frozen records.jsonl or expanded causal prefix JSONL")
    parser.add_argument("--marker", action="append", required=True, help="Literal substring, repeatable")
    args = parser.parse_args()
    if any(not m.strip() for m in args.marker):
        parser.error("--marker must contain text")
    print(json.dumps(profile(args.records, list(dict.fromkeys(args.marker))), ensure_ascii=False, indent=2))
