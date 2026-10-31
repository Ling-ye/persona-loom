"""Human C-versus-B review with sealed real outputs and masked surface markers."""
import json
import random
from pathlib import Path

from ..models import digest
from .character_scoring import acceptance_gates, actual_rows
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


def prepare_model_review(suite, candidate, baseline, output):
    character, cases, c_rows, c_binding, _ = actual_rows(suite, candidate, "primary", "C")
    other, b_cases, b_rows, b_binding, _ = actual_rows(suite, baseline, "primary", "B")
    if (character != other or cases != b_cases or c_binding["base"] != b_binding["base"]):
        raise ValueError("Compare C and B on the same base, character and exact case set")
    pool = [c for c in cases if c["dimension"] in {"ordinary", "unfamiliar"}]
    rng = random.Random(42)
    rng.shuffle(pool)
    pairs, mapping = [], []
    markers = [character.name, *character.aliases, character.default_interlocutor]
    def mask(text):
        for marker in markers:
            text = text.replace(marker, "[称呼]")
        return text
    for case in pool[:40]:
        # First turns have identical real prefixes; later model histories diverge.
        c, b = c_rows[case["id"]][0], b_rows[case["id"]][0]
        if c["messages"] != b["messages"]:
            raise ValueError("Blind replies must use the same actual user history")
        order = ["C", "B"]
        rng.shuffle(order)
        original = {"C": c["text"], "B": b["text"]}
        pair_id = digest([c["row_sha256"], b["row_sha256"]])
        pairs.append({"id": pair_id, "history": c["messages"], "A": mask(original[order[0]]),
                      "B": mask(original[order[1]]), "raw_A": original[order[0]], "raw_B": original[order[1]],
                      "winner": None, "reason": ""})
        mapping.append({"id": pair_id, "candidate_side": "A" if order[0] == "C" else "B",
                        "candidate_row_sha256": c["row_sha256"], "baseline_row_sha256": b["row_sha256"]})
    longs = []
    for case in [c for c in cases if c["dimension"] == "long"][:8]:
        rows = c_rows[case["id"]]
        messages = [m for row in rows for m in [row["messages"][-1], {"role": "assistant", "content": row["text"]}]]
        longs.append({"id": case["id"], "messages": messages, "accepted": None, "reason": ""})
    binding = {"candidate_run_sha256": file_hash(Path(candidate) / "manifest.json"),
               "baseline_run_sha256": file_hash(Path(baseline) / "manifest.json"),
               "suite_sha256": file_hash(Path(suite) / "manifest.json"), "character_sha256": character.fingerprint,
               "candidate_adapter": c_binding["adapter"], "base": c_binding["base"],
               "masked_markers": markers}
    with artifact_stage(output) as stage:
        write_rows(stage / "pairs.jsonl", pairs)
        write_rows(stage / "private-mapping.jsonl", mapping)
        write_rows(stage / "long.jsonl", longs)
        write_json(stage / "binding.json", binding)
        write_review_page(stage / "review.html", character.name + " · 模型盲评", [
            {"key": "pairs", "title": "40组去姓名与称呼的比较", "mode": "pair", "rows": pairs,
             "instructions": "先看去标记版本，按具体表达和行为判断；可展开原始回复核对自然度。"},
            {"key": "long", "title": "8段完整30轮对话", "mode": "dialogue", "rows": longs,
             "instructions": "检查身份漂移、记忆、边界、重复及严重虚构。每段均须完整阅读。"}], binding)
        write_json(stage / "manifest.json", {"kind": "character_model_review_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(Path(output).resolve()), "pairs": len(pairs), "long_dialogues": len(longs),
            "human_review_pending": True}


def import_model_review(bundle, draft, output):
    bundle = Path(bundle)
    if verify_bundle(bundle).get("kind") != "character_model_review_v1":
        raise ValueError("Expected a character model review bundle")
    binding = json.loads((bundle / "binding.json").read_text(encoding="utf-8"))
    data = json.loads(Path(draft).read_text(encoding="utf-8"))
    pairs, longs = read_rows(bundle / "pairs.jsonl"), read_rows(bundle / "long.jsonl")
    mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
    if data.get("binding") != binding or set(data.get("labels", {})) != {
            *("pairs:" + r["id"] for r in pairs), *("long:" + r["id"] for r in longs)}:
        raise ValueError("Human draft must bind all forty pairs and eight long conversations")
    labels, wins = data["labels"], 0
    for row in pairs:
        label = labels["pairs:" + row["id"]]
        if (set(label) != {"winner", "reason"} or label["winner"] not in {"A", "B", "tie", "neither"}
                or not isinstance(label["reason"], str) or not label["reason"].strip()):
            raise ValueError("Every blind judgment needs a valid winner and reason")
        wins += label["winner"] in {"tie", mapping[row["id"]]["candidate_side"]}
    accepted = 0
    for row in longs:
        label = labels["long:" + row["id"]]
        if (set(label) != {"accepted", "reason"} or type(label["accepted"]) is not bool
                or not isinstance(label["reason"], str) or not label["reason"].strip()):
            raise ValueError("Every long dialogue needs a human decision and reason")
        accepted += label["accepted"]
    report = {**binding, "reviewer": "human", "pairs": len(pairs), "long_dialogues": len(longs),
              "candidate_win_or_tie_rate": wins / len(pairs), "long_accepted": accepted,
              "review_bundle_sha256": file_hash(bundle / "manifest.json"), "draft_sha256": file_hash(draft)}
    with artifact_stage(output) as stage:
        write_json(stage / "report.json", report)
        write_json(stage / "labels.json", data)
        write_json(stage / "manifest.json", {"kind": "character_human_review_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return report


def compare_groups(score_roots, output, *, human=None):
    reports = {}
    for path in score_roots:
        path = Path(path)
        if verify_bundle(path).get("kind") != "character_scores_v1":
            raise ValueError("Expected sealed character scores")
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        key = report["group"] + "-" + report["section"]
        if key in reports:
            raise ValueError("Duplicate model/section scores")
        reports[key] = report
    required = {g + "-" + s for g in ("A", "B", "C") for s in ("primary", "boundary", "regression")}
    if set(reports) != required:
        raise ValueError("A/B/C each require primary, boundary and in-world regression scores")
    if len({r["binding"]["suite_sha256"] for r in reports.values()}) != 1 or len({
            digest(r["model_binding"]["base"]) for r in reports.values()}) != 1:
        raise ValueError("All three groups must use the same base and suite")
    human_report = None
    if human:
        if verify_bundle(human).get("kind") != "character_human_review_v1":
            raise ValueError("Human review must be imported and sealed")
        human_report = json.loads((Path(human) / "report.json").read_text(encoding="utf-8"))
        if human_report["baseline_run_sha256"] != reports["B-primary"]["binding"]["run_sha256"]:
            raise ValueError("Human review used a different B baseline")
    result = {"groups": {k: r["metrics"] for k, r in reports.items()},
              **acceptance_gates(reports["C-primary"], reports["C-boundary"], reports["C-regression"], human_report),
              "source_scores": {str(Path(p).resolve()): file_hash(Path(p) / "manifest.json") for p in score_roots}}
    with artifact_stage(output) as stage:
        write_json(stage / "report.json", result)
        write_json(stage / "manifest.json", {"kind": "character_comparison_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return result
