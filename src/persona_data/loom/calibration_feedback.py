"""Record real draft choices without inventing reasons or granting approval."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from ..models import digest
from .release import verify_release
from .store import file_hash, read_rows, write_json, write_rows

ASSETS = {
    "blind-pairs.jsonl": "blind_sha256",
    "private-mapping.jsonl": "mapping_sha256",
    "multi-turn.jsonl": "multi_sha256",
    "private-alternatives.jsonl": "alternatives_sha256",
    "private-candidate-reviews.jsonl": "candidate_reviews_sha256",
    "private-annotation-normalizations.jsonl": "annotation_normalizations_sha256",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)


def indexed(rows, key="id"):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate source records")
    return result


def body_length(record):
    text = record["messages"][-1]["content"]
    lyric = record["annotations"][-1].get("lyric_text")
    if lyric:
        text = text.replace(lyric, "")
    return len(text.replace("ヰヰ", ""))


def wilson_interval(successes, total):
    if not total:
        return None
    z = statistics.NormalDist().inv_cdf(.975)
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def analyze_draft(store, bundle, draft_path, release, output):
    """Only fully selected, source-bound drafts enter the feedback namespace."""
    bundle, release, output = (Path(p).resolve() for p in (bundle, release, output))
    if output.exists():
        raise ValueError("Feedback output is immutable; use a new version")
    if output.is_relative_to(bundle) or output.is_relative_to(release):
        raise ValueError("Feedback must be outside immutable source artifacts")
    binding = load_json(bundle / "binding.json")
    for name, field in ASSETS.items():
        if field not in binding or file_hash(bundle / name) != binding[field]:
            raise ValueError("Original calibration bundle changed: " + name)
    manifest = verify_release(release)
    if (not manifest.complete or file_hash(release / "manifest.json") != binding["release_manifest_sha256"]
            or manifest.recipe_sha256 != binding["recipe_sha256"]
            or manifest.behavior_sha256 != binding["behavior_sha256"]):
        raise ValueError("Draft does not bind to this complete release")
    draft_raw = Path(draft_path).read_bytes()
    draft = json.loads(draft_raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(draft, dict) or set(draft) != {"binding", "labels"} or draft["binding"] != binding:
        raise ValueError("Draft belongs to a different calibration bundle")
    labels = draft["labels"]
    pairs = indexed(read_rows(bundle / "blind-pairs.jsonl"))
    multi = indexed(read_rows(bundle / "multi-turn.jsonl"))
    mapping = indexed(read_rows(bundle / "private-mapping.jsonl"))
    sources = indexed(read_rows(release / "conversations.jsonl"))
    alternatives = indexed(read_rows(bundle / "private-alternatives.jsonl"), "pair_id")
    if (len(pairs) != binding["pairs"] or len(multi) != binding["dialogues"]
            or set(mapping) != set(pairs) or set(alternatives) != set(pairs)):
        raise ValueError("Calibration source counts or mappings changed")
    allowed = {**{"blind-pairs:" + key: ("winner", row) for key, row in pairs.items()},
               **{"multi-turn:" + key: ("accepted", row) for key, row in multi.items()}}
    if not isinstance(labels, dict) or set(labels) != set(allowed):
        raise ValueError("Incomplete or unknown draft selections")
    reason_count = 0
    for key, (field, _) in allowed.items():
        label = labels[key]
        if not isinstance(label, dict) or set(label) - {field, "reason"}:
            raise ValueError("Unknown draft label fields")
        if (field == "winner" and (not isinstance(label.get(field), str)
                                  or label[field] not in {"A", "B", "tie", "neither"})
                or field == "accepted" and type(label.get(field)) is not bool):
            raise ValueError("Missing or invalid draft selection")
        if "reason" in label and not isinstance(label["reason"], str):
            raise ValueError("Draft reasons must be strings when supplied")
        reason_count += bool(label.get("reason", "").strip())
    cases, merged_pairs, merged_multi = [], [], []
    for key, pair in pairs.items():
        row = mapping[key]
        source = sources[row["record_id"]]
        alternative = alternatives[key]["candidate"]
        if (sorted([row["A"], row["B"]]) != ["alternative", "original"]
                or row["category"] != source["plan"]["category"]
                or row["teacher_winner"] not in {"A", "B", "tie", "neither"}
                or alternatives[key]["source_record_id"] != source["id"]
                or alternative["id"] != row["alternative_record_id"]
                or pair["history"] != source["messages"][:-1]
                or alternative["messages"][:-1] != pair["history"]):
            raise ValueError("Source history or candidate mapping changed")
        records = {"original": source, "alternative": alternative}
        if any(pair[side] != records[row[side]]["messages"][-1]["content"] for side in ("A", "B")):
            raise ValueError("Candidate text does not match its bound source")
        label = labels["blind-pairs:" + key]
        winner = label["winner"]
        preferred = row[winner] if winner in {"A", "B"} else winner
        case = {"id": key, "record_id": source["id"], "plan_id": source["plan"]["id"],
                "category": row["category"], "split": source["plan"]["split"],
                "human_winner": winner, "human_reason": label.get("reason"),
                "preferred_candidate": preferred, "teacher_winner": row["teacher_winner"],
                "teacher_reason": row["teacher_reason"], "agreement": winner == row["teacher_winner"],
                "body_characters": {name: body_length(r) for name, r in records.items()},
                "original_final_reply": source["messages"][-1]["content"],
                "alternative_final_reply": alternative["messages"][-1]["content"],
                "reviewer": "human", "reasons_inferred": False}
        cases.append(case)
        merged_pairs.append({**pair, **label})
    for key, row in multi.items():
        if row["messages"] != sources[key]["messages"]:
            raise ValueError("Multi-turn review does not match its bound source")
        merged_multi.append({**row, **labels["multi-turn:" + key]})

    def summarize(rows):
        return {"pairs": len(rows), "agreed": sum(r["agreement"] for r in rows),
                "agreement": sum(r["agreement"] for r in rows) / len(rows),
                "agreement_wilson_95": wilson_interval(sum(r["agreement"] for r in rows), len(rows)),
                "preferred": dict(Counter(r["preferred_candidate"] for r in rows))}

    decisive = [r for r in cases if r["human_winner"] in {"A", "B"}]
    lengths = [(r["body_characters"][r["preferred_candidate"]],
                r["body_characters"]["alternative" if r["preferred_candidate"] == "original" else "original"])
               for r in decisive]
    original_wins = sum(r["preferred_candidate"] == "original" for r in decisive)
    report = {"schema_version": "loom/calibration-feedback/1", "binding": binding,
              "analysis_engine_sha256": file_hash(Path(__file__)),
              "human_source": {"draft_sha256": hashlib.sha256(draft_raw).hexdigest(), "inferred_reasons": False},
              "selection_complete": True, "reasons_complete": reason_count == len(allowed),
              "reasons_present": reason_count, "reasons_missing": len(allowed) - reason_count,
              "status": "selections_recorded" if reason_count == len(allowed) else "selections_recorded_reasons_missing",
              "summary": summarize(cases),
              "by_category": {category: summarize([r for r in cases if r["category"] == category])
                              for category in sorted({r["category"] for r in cases})},
              "by_split": {split: summarize([r for r in cases if r["split"] == split])
                           for split in sorted({r["split"] for r in cases})},
              "display_side_choices": dict(Counter(r["human_winner"] for r in cases)),
              "teacher_choices": dict(Counter(r["teacher_winner"] for r in cases)),
              "decisive_preferences": {"pairs": len(decisive), "original_wins": original_wins,
                  "alternative_wins": len(decisive) - original_wins,
                  "original_win_rate": original_wins / len(decisive) if decisive else None,
                  "original_win_rate_wilson_95": wilson_interval(original_wins, len(decisive))},
              "multi_turn": {"reviewed": len(multi), "accepted": sum(r["accepted"] for r in merged_multi)},
              "body_length_comparison": {"decisive_pairs": len(lengths),
                  "preferred_mean_characters": statistics.mean(a for a, _ in lengths) if lengths else None,
                  "other_mean_characters": statistics.mean(b for _, b in lengths) if lengths else None,
                  "preferred_shorter": sum(a < b for a, b in lengths),
                  "definition": "Unicode codepoints excluding exact annotated lyric and nickname; descriptive only"},
              "approved_for_expansion": False, "training_ready": False, "dpo_pairs_created": 0,
              "limitations": ["Missing reasons remain missing; choices do not explain the user's reasoning.",
                  "Comparisons are synthetic candidates, not trained-model win rates.",
                  "Style preference does not establish factual support or waive hard gates.",
                  "Display-side counts and response length do not establish a causal preference.",
                  "Wilson 95% intervals treat pairs as independent; shared sources limit this approximation.",
                  "This report does not grant expansion or training approval."]}
    report["id"] = digest(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".feedback-", dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / "review-draft.json").write_bytes(draft_raw)
        write_json(stage / "report.json", report)
        write_rows(stage / "pair-selections.jsonl", merged_pairs)
        write_rows(stage / "multi-turn-selections.jsonl", merged_multi)
        write_rows(stage / "cases.jsonl", cases)
        write_json(stage / "manifest.json", {"id": report["id"], "kind": "human_calibration_feedback",
            "release_manifest_sha256": binding["release_manifest_sha256"],
            "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        stage.rename(output)
    store.put("calibration_feedback", report["id"], report)
    return {"id": report["id"], "output": str(output), "summary": report["summary"],
            "multi_turn": report["multi_turn"], "reasons_missing": report["reasons_missing"],
            "approved_for_expansion": False}
