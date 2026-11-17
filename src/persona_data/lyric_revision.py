"""Explicit scenario revisions and strictly compatible accepted-sample reuse."""
import copy

from .models import AdapterError


def apply_prompt_overrides(rows, overrides):
    result = copy.deepcopy(rows)
    by_number = {row["number"]: row for row in result}
    for key, prompts in overrides.items():
        number = int(key)
        row = by_number.get(number)
        if (not row or row.get("old_version") or row["topic"] != "daily" or row["fact_evidence_ids"]
                or not isinstance(prompts, list) or any(not isinstance(p, str) or not p.strip() for p in prompts)):
            raise AdapterError("invalid_prompt_override", "Only non-comparison daily prompts without facts may change")
        users = [m for m in row["messages"] if m["role"] == "user"]
        if len(users) != len(prompts):
            raise AdapterError("invalid_prompt_override", "Keep the original dialogue turn count")
        row["original_body_messages"] = copy.deepcopy(row["messages"])
        for message, prompt in zip(users, prompts):
            message["content"] = prompt
    return result


def compatible_snapshot(previous, current):
    keys = ("pipeline", "base_build", "base_snapshot", "lyric_versions", "lyric_splits", "lyric_clusters",
            "body_review_hash", "sources", "model", "effort", "tokenizer", "max_tokens")
    if any(previous.get(key) != current.get(key) for key in keys):
        return False
    controls = ("target", "system_prompt", "lyrics", "max_body_chars")
    return all(previous["recipe"].get(key) == current["recipe"].get(key) for key in controls)


def reusable_candidate(candidate, base):
    return (
        candidate["topic"] == base["topic"]
        and candidate["fact_evidence_ids"] == base["fact_evidence_ids"]
        and candidate["shared_style_evidence_ids"] == base["shared_style_evidence_ids"]
        and [m for m in candidate["messages"] if m["role"] == "user"]
        == [m for m in base["messages"] if m["role"] == "user"]
    )
