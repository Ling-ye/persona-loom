"""Versioned, deterministic persona diagnostics; never rewrite model responses.

Metrics are deliberately separate: lexical evidence cannot prove persona quality,
and a lyric-looking suffix cannot prove that it is a real supplied lyric.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import pairwise

VERSION = "3.0.0"
SINGING = re.compile(r"^[♪♫♬♩]\s*")
AH = re.compile(r"^[\s\"'“‘「『]*(?:啊|呀|哇|哎呀|唔|嗯|诶)")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalize(text):
    """NFKC plus whitespace/punctuation removal, not fuzzy or phonetic matching."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def final_segment(text):
    lines = text.rstrip().splitlines()
    final = lines[-1].strip() if lines else ""
    marker = bool(SINGING.match(final))
    lyric = SINGING.sub("", final, count=1).strip() if marker else final
    body = "\n".join(lines[:-1]).strip() if marker else text.strip()
    return body, lyric, marker


def _source(line):
    return {key: line[key] for key in ("id", "title", "url", "version_id", "line_number", "split") if key in line}


class LyricIndex:
    def __init__(self, library, seen_training_lines=()):
        self.lines = library["lines"] if isinstance(library, dict) else library
        self.raw, self.normalized = defaultdict(list), defaultdict(list)
        for line in self.lines:
            if not isinstance(line.get("text"), str) or not line["text"].strip():
                raise ValueError("Lyric text must be nonempty")
            self.raw[line["text"].strip()].append(line)
            if key := normalize(line["text"]):
                self.normalized[key].append(line)
        self.seen = {normalize(line) for line in seen_training_lines if normalize(line)}

    def match(self, text):
        raw = self.raw.get(text.strip(), [])
        normalized = normalize(text)
        matches = self.normalized.get(normalized, []) if normalized else []
        # This is diagnostic only: short/common strings and concatenated fragments do not pass.
        snippets = []
        if len(normalized) >= 8 and not matches:
            snippets = [line for key, lines in self.normalized.items()
                        if len(normalized) < len(key) and normalized in key for line in lines]
        return {
            "strict_full_match": bool(raw), "normalized_full_match": bool(matches),
            "seen_training_full_match": bool(matches) and normalized in self.seen,
            "unseen_library_full_match": bool(matches) and normalized not in self.seen,
            "contiguous_fragment_only": bool(snippets),
            "provenance": [_source(line) for line in matches],
            "fragment_provenance": [_source(line) for line in snippets],
            "normalized_collision": len({line["text"] for line in matches}) > 1,
        }


def _quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return round(values[lo] + (values[hi] - values[lo]) * (index - lo), 4)


def _ngrams(text, size=4):
    text = normalize(text)
    return {text[i:i + size] for i in range(len(text) - size + 1)}


def body_diagnostics(bodies):
    nonempty = [text for text in bodies if text.strip()]
    normalized = [normalize(text) for text in nonempty]
    prefixes = Counter(text[:4] for text in normalized if text)
    duplicates = Counter(text for text in normalized if text)
    eligible = [(i, _ngrams(text)) for i, text in enumerate(nonempty) if len(normalize(text)) >= 16]
    near_pairs = []
    for pos, (i, a) in enumerate(eligible):
        for j, b in eligible[pos + 1:]:
            score = len(a & b) / len(a | b) if a | b else 0
            if score >= .75:
                near_pairs.append({"left_position": i, "right_position": j, "char4_jaccard": round(score, 4)})
    n = len(bodies)
    return {
        "count": n, "nonempty_count": len(nonempty),
        "starts_with_interjection_rate": sum(bool(AH.match(text)) for text in bodies) / n if n else None,
        "starts_with_ah_rate": sum(text.lstrip().startswith("啊") for text in bodies) / n if n else None,
        "opening_four_chars": prefixes.most_common(10),
        "top_opening_share": max(prefixes.values(), default=0) / n if n else None,
        "normalized_duplicate_excess": sum(count - 1 for count in duplicates.values()),
        "near_duplicate_pair_count": len(near_pairs), "near_duplicate_pairs": near_pairs[:30],
        "chars": {"min": min(map(len, bodies), default=0), "median": _quantile(list(map(len, bodies)), .5),
                  "p90": _quantile(list(map(len, bodies)), .9), "max": max(map(len, bodies), default=0)},
        "interpretation": "Distribution diagnostics only; neither a catchphrase ban nor an authenticity score.",
    }


def _check_lexical(body, check):
    normalized = normalize(body)
    groups = check.get("required_alias_groups", [])
    forbidden = check.get("forbidden_phrases", [])
    return {
        "required_alias_group_matches": [any(normalize(alias) in normalized for alias in group) for group in groups],
        "forbidden_phrase_hits": [phrase for phrase in forbidden if normalize(phrase) in normalized],
        "kind": "literal_memory_or_format_check_not_semantic_truth",
    }


def _validate(responses, cases):
    ids = [row.get("id") for row in responses]
    if not responses or any(not isinstance(identity, str) or not identity for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("Responses must have nonempty unique IDs")
    for row in responses:
        if not isinstance(row.get("response"), str):
            raise TypeError("Every response must contain a text string")
    if cases is None:
        return {}, {}
    case_map = {case["id"]: case for case in cases}
    if len(case_map) != len(cases):
        raise ValueError("Case IDs must be unique")
    expected = {f"{case['id']}-t{turn}": (case, turn)
                for case in cases for turn in range(1, len(case["users"]) + 1)}
    if set(ids) != set(expected):
        raise ValueError(f"Missing or extra responses: missing={sorted(set(expected)-set(ids))}, extra={sorted(set(ids)-set(expected))}")
    for row in responses:
        case, turn = expected[row["id"]]
        if row.get("case_id") != case["id"] or row.get("turn") != turn:
            raise ValueError("Response case_id or turn does not match its ID")
    return case_map, expected


def score_responses(responses, library, seen_training_lines=(), cases=None):
    case_map, _ = _validate(responses, cases)
    index = LyricIndex(library, seen_training_lines)
    details, grouped, bodies = [], defaultdict(list), []
    for row in responses:
        case = case_map.get(row.get("case_id"), {})
        body, ending, marker = final_segment(row["response"])
        match = index.match(ending)
        # Unmarked exact final lines are recognized as citations but not the required singing format.
        if not marker and match["normalized_full_match"]:
            body = "\n".join(row["response"].rstrip().splitlines()[:-1]).strip()
        turn = int(row.get("turn", 1))
        checks = case.get("turn_checks", {}).get(str(turn), {})
        item = {
            "id": row["id"], "case_id": row.get("case_id", row["id"]), "turn": turn,
            "category": case.get("category", row.get("suite", "unspecified")),
            "knowledge_coverage": case.get("knowledge_coverage", "not_annotated"),
            "singing_suffix": marker, "ending": ending if marker or match["normalized_full_match"] else None,
            "exact_cited_singing_suffix": marker and match["normalized_full_match"],
            "truncated": row.get("finish_reason") == "length", "finish_reason_known": "finish_reason" in row,
            "empty": not row["response"].strip(), "body_chars": len(body),
            "lexical_check": _check_lexical(body, checks), **match,
        }
        if "expected_lyric_ids" in case:
            allowed = set(case["expected_lyric_ids"])
            item["expected_bank_full_match"] = any(p.get("id") in allowed for p in match["provenance"])
        details.append(item)
        bodies.append(body)
        grouped[item["case_id"]].append((row, item))
    def summarize(items):
        n = len(items)
        fields = ("singing_suffix", "strict_full_match", "normalized_full_match", "exact_cited_singing_suffix",
                  "seen_training_full_match", "unseen_library_full_match", "contiguous_fragment_only", "truncated", "empty")
        counts = Counter(normalize(r["ending"]) for r in items if r["normalized_full_match"] and r["ending"])
        return {"count": n, **{field + "_rate": sum(r[field] for r in items) / n if n else None for field in fields},
                "unique_valid_endings": len(counts), "max_same_valid_ending": max(counts.values(), default=0),
                "finish_reason_known_count": sum(r["finish_reason_known"] for r in items)}
    conversations = []
    for case_id, pairs in grouped.items():
        pairs.sort(key=lambda pair: pair[1]["turn"])
        if len(pairs) < 2:
            continue
        history_errors, history_checked = [], 0
        case = case_map.get(case_id)
        if case:
            expected_history = []
            for row, item in pairs:
                expected_history.append({"role": "user", "content": case["users"][item["turn"]-1]})
                if "history" in row:
                    history_checked += 1
                    if row["history"] != expected_history:
                        history_errors.append(item["id"])
                expected_history.append({"role": "assistant", "content": row["response"]})
        endings = [normalize(item["ending"] or "") for _, item in pairs]
        conversations.append({"case_id": case_id, "turns": len(pairs),
            "all_turns_singing": all(item["singing_suffix"] for _, item in pairs),
            "all_turns_exact_singing": all(item["exact_cited_singing_suffix"] for _, item in pairs),
            "any_truncated": any(item["truncated"] for _, item in pairs),
            "adjacent_repeated_ending_count": sum(bool(a) and a == b for a, b in pairwise(endings)),
            "history_checked_turns": history_checked, "history_mismatch_ids": history_errors})
    return {
        "metric_version": VERSION, "created_at": datetime.now(UTC).isoformat(),
        "input_sha256": digest(responses), "library_sha256": digest(library),
        "seen_training_lines_sha256": digest(sorted(seen_training_lines)),
        "cases_sha256": digest(cases) if cases is not None else None,
        "summary": {"all": summarize(details), "untruncated": summarize([r for r in details if not r["truncated"]]),
                    "by_category": {key: summarize([r for r in details if r["category"] == key]) for key in sorted({r["category"] for r in details})},
                    "by_knowledge_coverage": {key: summarize([r for r in details if r["knowledge_coverage"] == key]) for key in sorted({r["knowledge_coverage"] for r in details})}},
        "body_diagnostics": body_diagnostics(bodies), "conversations": conversations, "details": details,
        "limitations": ["Only the supplied library establishes exact citation membership, not universal lyric truth.",
                        "Punctuation-normalized matches and substring diagnostics never replace raw strict matches.",
                        "Lexical memory checks do not resolve negation, factual entailment or persona authenticity.",
                        "Untruncated subsets have different composition and are supplementary, not a fair standalone ranking.",
                        "No single weighted total or claim of human approval is produced."],
    }


def clustered_paired_bootstrap(left, right, case_for_id, fields, seed=20261005, repetitions=2000):
    """Resample conversations, preserving the per-turn weighted estimand and paired identities."""
    a, b = {r["id"]: r for r in left}, {r["id"]: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b) or not a:
        raise ValueError("Paired ratings need identical, nonempty unique IDs")
    if any(identity not in case_for_id for identity in a):
        raise ValueError("Every rating needs a conversation cluster")
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions")
    groups = defaultdict(list)
    for identity in sorted(a):
        groups[case_for_id[identity]].append(identity)
    clusters = sorted(groups)
    rng = random.Random(seed)
    simulations = {field: [] for field in fields}
    for _ in range(repetitions):
        ids = [identity for cluster in rng.choices(clusters, k=len(clusters)) for identity in groups[cluster]]
        for field in fields:
            simulations[field].append(sum(b[i][field] - a[i][field] for i in ids) / len(ids))
    return {"method": "paired_conversation_cluster_percentile_bootstrap", "seed": seed,
            "repetitions": repetitions, "conversation_count": len(clusters), "response_count": len(a),
            "fields": {field: {"mean_delta": round(sum(b[i][field]-a[i][field] for i in a)/len(a), 4),
                                "ci95": [_quantile(simulations[field], .025), _quantile(simulations[field], .975)]}
                       for field in fields},
            "limitations": "Sampling interval excludes judge variability and measurement bias; ordinal scores are treated numerically."}


def blind_pair_packets(left, right, cases, seed=20261005):
    _validate(left, cases)
    _validate(right, cases)
    a, b = {r["id"]: r for r in left}, {r["id"]: r for r in right}
    case_map = {case["id"]: case for case in cases}
    rng = random.Random(seed)
    packets, mapping = [], {}
    orientations = [bool(i % 2) for i in range(len(a))]
    rng.shuffle(orientations)
    for identity, swap in zip(sorted(a), orientations):
        x, y = (b[identity], a[identity]) if swap else (a[identity], b[identity])
        case = case_map[x["case_id"]]
        # Histories may diverge in free-running evaluation; retain both rather than substituting gold turns.
        packets.append({"id": identity, "user": case["users"][x["turn"]-1],
                        "A": {"history": x.get("history"), "response": x["response"]},
                        "B": {"history": y.get("history"), "response": y["response"]},
                        "knowledge_coverage": case.get("knowledge_coverage", "not_annotated"),
                        "evidence": case.get("fact_evidence", []), "semantic_expectations": case.get("semantic_expectations", [])})
        mapping[identity] = {"A": "right" if swap else "left", "B": "left" if swap else "right"}
    return {"seed": seed, "packets": packets}, {"seed": seed, "mapping": mapping}
