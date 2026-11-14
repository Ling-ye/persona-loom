"""A small human review pack drawn only from actual local model outputs."""
from __future__ import annotations

import random
from pathlib import Path

from ..models import digest
from .calibration_feedback import load_json
from .diagnostic_evaluation import actual_rows
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


def prepare_review(suite, selected_run, baseline_run, output):
    suite, selected_run, baseline_run, output = map(Path, (suite, selected_run, baseline_run, output))
    cases, _, selected, protocol = actual_rows(suite, selected_run)
    other_cases, _, baseline, other_protocol = actual_rows(suite, baseline_run)
    if cases != other_cases or protocol != other_protocol:
        raise ValueError("Blind comparisons require the same actual development protocol")
    rng = random.Random(42)
    chosen = []
    for category in ("speech", "reaction", "knowledge", "memory"):
        options = sorted((c for c in cases if c["category"] == category), key=lambda c: c["id"])
        if len(options) < 3:
            raise ValueError("Three cases per persona objective are required")
        chosen.extend(rng.sample(options, 3))
    sides = [False] * 6 + [True] * 6
    rng.shuffle(sides)
    pairs, mapping = [], []
    for i, (case, flipped) in enumerate(zip(chosen, sides, strict=True)):
        a, b = selected[case["id"]][0], baseline[case["id"]][0]
        if a["messages"] != b["messages"] or a["agent_system"] != b["agent_system"]:
            raise ValueError("Opening replies do not share the same input")
        pair_id = f"pilot-model-pair-{i + 1:02d}"
        pairs.append({"id": pair_id, "history": [{"role": "system", "content": a["agent_system"]}, *a["messages"]],
                      "A": (b if flipped else a)["text"], "B": (a if flipped else b)["text"],
                      "winner": None, "reason": ""})
        mapping.append({"id": pair_id, "case_id": case["id"], "category": case["category"],
            "A": "v9" if flipped else "selected_sft", "B": "selected_sft" if flipped else "v9",
            "selected_row_sha256": a["row_sha256"], "baseline_row_sha256": b["row_sha256"]})
    long_cases = sorted((c for c in cases if len(c["sessions"]) == 1 and len(c["users"]) >= 7), key=lambda c: c["id"])
    cross_cases = sorted((c for c in cases if len(c["sessions"]) == 3), key=lambda c: c["id"])
    if len(long_cases) < 2 or len(cross_cases) < 2:
        raise ValueError("Two long and two cross-session dialogues are required")
    multi, private_multi = [], []
    for i, case in enumerate([*rng.sample(long_cases, 2), *rng.sample(cross_cases, 2)]):
        messages = []
        starts = {s["start_turn"] for s in case["sessions"]}
        for row in selected[case["id"]]:
            if row["turn"] in starts:
                messages.append({"role": "system", "content": row["agent_system"]})
            messages += [row["messages"][-1], {"role": "assistant", "content": row["text"]}]
        key = f"pilot-model-dialogue-{i + 1:02d}"
        multi.append({"id": key, "messages": messages, "accepted": None, "reason": ""})
        private_multi.append({"id": key, "case_id": case["id"],
                              "source_row_sha256": [r["row_sha256"] for r in selected[case["id"]]]})
    binding = {"kind": "actual_model_pilot_review", "suite_sha256": file_hash(suite / "manifest.json"),
        "selected_run_sha256": file_hash(selected_run / "manifest.json"),
        "baseline_run_sha256": file_hash(baseline_run / "manifest.json"),
        "pair_content_sha256": digest(pairs), "multi_content_sha256": digest(multi),
        "pairs": 12, "dialogues": 4, "reasons_required": False}
    with artifact_stage(output) as stage:
        write_rows(stage / "blind-pairs.jsonl", pairs)
        write_rows(stage / "multi-turn.jsonl", multi)
        write_rows(stage / "private-mapping.jsonl", mapping)
        write_rows(stage / "private-multi.jsonl", private_multi)
        write_json(stage / "binding.json", binding)
        write_review_page(stage / "review.html", "ヰ世界情緒 · 多轮 SFT 实际输出", [
            {"key": "blind-pairs", "title": "12 组实际模型比较", "mode": "pair", "rows": pairs,
             "instructions": "两条回复来自相同输入。按说话方式、反应、事实与记忆判断；理由可选。"},
            {"key": "multi-turn", "title": "4 段多轮实际对话", "mode": "dialogue", "rows": multi,
             "instructions": "检查实际回复是否承接用户、记忆更新是否正确、是否重复；理由可选。"}],
            binding, require_reason=False)
        write_json(stage / "manifest.json", {"kind": "actual_model_pilot_review", "human_labels_filled": False,
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "pairs": 12, "dialogues": 4, "human_labels_filled": False}


def import_review(bundle, draft, output):
    bundle, draft, output = map(Path, (bundle, draft, output))
    verify_bundle(bundle)
    binding = load_json(bundle / "binding.json")
    value = load_json(draft)
    if set(value) != {"binding", "labels"} or value["binding"] != binding:
        raise ValueError("Draft belongs to another actual-model review bundle")
    pairs, multi = read_rows(bundle / "blind-pairs.jsonl"), read_rows(bundle / "multi-turn.jsonl")
    if digest(pairs) != binding["pair_content_sha256"] or digest(multi) != binding["multi_content_sha256"]:
        raise ValueError("Original candidates changed")
    expected = {**{"blind-pairs:" + r["id"]: "winner" for r in pairs},
                **{"multi-turn:" + r["id"]: "accepted" for r in multi}}
    labels = value["labels"]
    if not isinstance(labels, dict) or set(labels) != set(expected):
        raise ValueError("Missing or unknown actual-model labels")
    for key, field in expected.items():
        row = labels[key]
        if (not isinstance(row, dict) or set(row) - {field, "reason"}
                or field == "accepted" and type(row.get(field)) is not bool
                or field == "winner" and (not isinstance(row.get(field), str) or row[field] not in {"A", "B", "tie", "neither"})
                or "reason" in row and not isinstance(row["reason"], str)):
            raise ValueError("Invalid actual-model human label")
    with artifact_stage(output) as stage:
        (stage / "review-draft.json").write_bytes(draft.read_bytes())
        write_json(stage / "report.json", {"binding": binding, "selection_complete": True,
            "reasons_present": sum(bool(v.get("reason", "").strip()) for v in labels.values()),
            "inferred_reasons": False, "approved_for_expansion": False, "model_accepted": False})
        write_json(stage / "manifest.json", {"kind": "actual_model_pilot_human_feedback",
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "selection_complete": True}
