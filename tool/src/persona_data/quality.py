from __future__ import annotations

import json
import random
import re
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from .models import Candidate, digest


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


@lru_cache(maxsize=8192)
def shingles(text, size=5):
    text = compact(text)
    return {text[i:i + size] for i in range(max(1, len(text) - size + 1))}


def similarity(left, right):
    a, b = shingles(left), shingles(right)
    return len(a & b) / max(1, len(a | b))


def source_group(document):
    if document.get("group_key"):
        return document["group_key"]
    p = urlparse(document["url"])
    path = p.path.removesuffix("/amp")
    # Numbered pages of one interview must never land in different splits.
    path = re.sub(r"_\d+(?=\.html$)", "", path)
    path = re.sub(r"/page/\d+/?$", "", path)
    if "natalie.mu" in p.netloc:
        path = re.sub(r"/page/\d+$", "", path)
    return p.netloc + path


def assign_splits(documents, seed=42):
    parents = {d["id"]: d["id"] for d in documents}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for i, left in enumerate(documents):
        for right in documents[:i]:
            a, b = left["document"], right["document"]
            if (source_group(a) == source_group(b)
                    or compact(a["text"]) == compact(b["text"])
                    or similarity(a["text"], b["text"]) >= 0.78):
                parents[root(left["id"])] = root(right["id"])
    groups = {}
    for doc in documents:
        groups.setdefault(root(doc["id"]), []).append(doc["id"])
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    count = len(ordered)
    # Ensure held-out groups when the corpus can support them. Never split one document.
    test = max(1, round(count * 0.1)) if count >= 3 else 0
    validation = max(1, round(count * 0.1)) if count >= 3 else 0
    result, clusters = {}, {}
    for i, group in enumerate(ordered):
        split = "test" if i < test else "validation" if i < test + validation else "train"
        for version in groups[group]:
            result[version] = split
            clusters[version] = digest(sorted(groups[group]))
    return result, clusters


def validate_candidate(candidate: Candidate, allowed_evidence, existing, max_chars=7000):
    reasons = []
    if not candidate.evidence_ids or not set(candidate.evidence_ids) <= set(allowed_evidence):
        reasons.append("missing_or_foreign_evidence")
    messages = candidate.messages
    if len(messages) not in {2, 4, 6}:
        reasons.append("invalid_turn_count")
    if any(m.role != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(messages)):
        reasons.append("invalid_role_order")
    text = "\n".join(m.content for m in messages)
    if not text.strip() or len(text) > max_chars or any(not m.content.strip() for m in messages):
        reasons.append("invalid_length")
    if re.search(r"<think>|</think>|<\|im_start\|>|<\|im_end\|>", text):
        reasons.append("training_control_tokens")
    answers = "\n".join(m.content for m in messages if m.role == "assistant")
    if len(re.findall(r"[\u4e00-\u9fff]", answers)) < 5:
        reasons.append("not_chinese")
    for previous in existing:
        old = previous.get("candidate", previous)
        old_text = "\n".join(m["content"] for m in old["messages"])
        old_answers = "\n".join(m["content"] for m in old["messages"] if m["role"] == "assistant")
        if (compact(text) == compact(old_text) or compact(answers) == compact(old_answers)
                or similarity(answers, old_answers) >= 0.72
                or similarity(candidate.scenario, old["scenario"]) >= 0.85):
            reasons.append("duplicate_or_near_duplicate")
            break
    return reasons


def system_message(name, profile):
    traits = profile.get("style_guide", [])
    return {"role": "system", "content": (
        f"你正在进行以{name}公开表达风格为参考的中文角色扮演。"
        "保持自然交流，不虚构未公开的经历或当前活动；资料不足时坦诚说明。"
        + "表达要求：" + "；".join(traits)
    )}


def as_messages(candidate, name, profile):
    payload = candidate.model_dump() if isinstance(candidate, Candidate) else candidate
    return [system_message(name, profile), *payload["messages"]]


def atomic_json(path, value):
    """Publish a complete snapshot; concurrent writers use separate temporary files."""
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
