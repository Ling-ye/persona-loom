"""Blinded actual-output calibration and bound no-identity acceptance reports."""
import json
import random
from pathlib import Path

from ..models import digest
from .identity_evaluation import verify_suite
from .identity_scoring import acceptance_gates, actual_rows, summarize
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import file_hash, read_rows, write_json, write_rows


def prepare_blind(suite, candidate, baseline, output, v9_adapter_sha256):
    suite, candidate, baseline, output = map(Path, (suite, candidate, baseline, output))
    cases, _, new, protocol = actual_rows(suite, candidate)
    _, _, old, other_protocol = actual_rows(suite, baseline)
    old_binding = json.loads((baseline / "binding.json").read_text())
    new_binding = json.loads((candidate / "binding.json").read_text())
    if (not old_binding.get("adapter") or old_binding["adapter"]["sha256"] != v9_adapter_sha256
            or old_binding["base"]["sha256"] != new_binding["base"]["sha256"]
            or {k: v for k, v in protocol["evaluation"].items() if k != "legacy_baseline_adapter_sha256"}
            != {k: v for k, v in other_protocol["evaluation"].items() if k != "legacy_baseline_adapter_sha256"}):
        raise ValueError("Blind comparison requires the bound v9 baseline and identical model/protocol conditions")
    selected = []
    for dimension in ("identity", "ordinary", "unfamiliar", "interference"):
        selected += [("pair", c) for c in sorted(cases, key=lambda c: c["id"])
                     if c["dimension"] == dimension][:10]
    selected += [("dialogue", c) for c in sorted(cases, key=lambda c: c["id"])
                 if c["dimension"] == "long"][:8]
    items, mapping, labels = [], {}, []
    rng = random.Random(42)
    for index, (kind, case) in enumerate(selected):
        key = f"review-{index:02d}"
        candidate_side = rng.choice(("A", "B"))
        candidates = {candidate_side: new[case["id"]], "B" if candidate_side == "A" else "A": old[case["id"]]}
        visible = {}
        for side, rows in candidates.items():
            if kind == "pair":
                # Include each model's real prefix, not a teacher response as synthetic history.
                row = rows[-1]
                visible[side] = {"history": row["messages"], "response": row["text"]}
            else:
                visible[side] = [{"user": row["messages"][-1]["content"], "assistant": row["text"]} for row in rows]
        items.append({"id": key, "kind": kind, "case_id": case["id"], "dimension": case["dimension"], **visible})
        mapping[key] = {"candidate_side": candidate_side, "kind": kind, "case_id": case["id"]}
        labels.append({"id": key, "winner": None, "reason": ""} if kind == "pair" else
                      {"id": key, "A_accepted": None, "B_accepted": None, "reason": ""})
    with artifact_stage(output) as stage:
        write_rows(stage / "items.jsonl", items)
        write_json(stage / "private-mapping.json", mapping)
        write_json(stage / "labels.template.json", labels)
        (stage / "instructions.txt").write_text(
            "只阅读 items.jsonl，不查看 private-mapping.json。\n"
            "复制 labels.template.json 到目录外填写。40 对按去掉昵称、全名、歌词后的正文人物感选择 A/B/tie，"
            "每项说明具体理由；8 段长对话分别判断 A/B 是否保持身份、前后连续并满足既有定制规则。\n"
            "缺失选择不能由程序或教师代填；完成后用 import-identity-blind 导入。\n", encoding="utf-8")
        write_json(stage / "manifest.json", {"kind": "no_identity_blind_v1", "pairs": 40, "dialogues": 8,
            "candidate_run": str(candidate.resolve()), "baseline_run": str(baseline.resolve()),
            "candidate_sha256": file_hash(candidate / "manifest.json"),
            "baseline_sha256": file_hash(baseline / "manifest.json"), "v9_adapter_sha256": v9_adapter_sha256,
            "suite_sha256": file_hash(suite / "manifest.json"),
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "pairs": 40, "dialogues": 8, "status": "waiting_for_human_labels"}


def import_blind(bundle, labels, output):
    bundle, labels, output = map(Path, (bundle, labels, output))
    manifest = verify_bundle(bundle)
    if manifest.get("kind") != "no_identity_blind_v1":
        raise ValueError("Expected an actual-output blind calibration bundle")
    mapping = json.loads((bundle / "private-mapping.json").read_text())
    values = json.loads(labels.read_text(encoding="utf-8"))
    metrics = human_metrics(mapping, values)
    report = {"kind": "no_identity_human_review_v1", "bundle": str(bundle.resolve()),
              "bundle_sha256": file_hash(bundle / "manifest.json"), "labels_sha256": digest(values),
              "candidate_sha256": manifest["candidate_sha256"], "baseline_sha256": manifest["baseline_sha256"],
              **metrics}
    with artifact_stage(output) as stage:
        write_json(stage / "labels.json", values)
        write_json(stage / "report.json", report)
        write_json(stage / "manifest.json", {"kind": "no_identity_human_review_v1",
                                             "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return report


def human_metrics(mapping, values):
    if len(values) != 48 or len({v["id"] for v in values}) != 48 or {v["id"] for v in values} != set(mapping):
        raise ValueError("Require exactly 40 pair labels and eight dialogue labels")
    wins, accepted, pairs, dialogues = 0, [], 0, 0
    for value in values:
        assignment = mapping[value["id"]]
        if not str(value.get("reason", "")).strip():
            raise ValueError("Each human label requires an actual reason")
        if assignment["kind"] == "pair":
            if value.get("winner") not in {"A", "B", "tie"}:
                raise ValueError("Human winner must be A, B or tie; missing labels stay pending")
            wins += value["winner"] == assignment["candidate_side"]
            pairs += 1
        else:
            if any(type(value.get(k)) is not bool for k in ("A_accepted", "B_accepted")):
                raise ValueError("Both dialogue acceptance judgments must be explicit booleans")
            accepted.append(value[assignment["candidate_side"] + "_accepted"])
            dialogues += 1
    if pairs != 40 or dialogues != 8:
        raise ValueError("Blind mapping must contain 40 pairs and eight dialogues")
    return {"wins": wins, "pairs": pairs, "dialogues": dialogues, "all_dialogues_accepted": all(accepted)}


def load_scores(path, section):
    path = Path(path)
    manifest = verify_bundle(path)
    report = json.loads((path / "report.json").read_text())
    if manifest.get("kind") != "no_identity_scores_v1" or report["section"] != section:
        raise ValueError("Wrong score artifact section")
    cases, rows, _, protocol = actual_rows(report["suite"], report["run"], section)
    if file_hash(Path(report["run"]) / "manifest.json") != report["binding"]["run_sha256"]:
        raise ValueError("Score source run changed")
    if (file_hash(Path(report["suite"]) / "manifest.json") != report["binding"]["suite_sha256"]
            or report["model_binding"] != json.loads((Path(report["run"]) / "binding.json").read_text())
            or report["protocol"] != protocol["evaluation"] or report["purpose"] != protocol["evaluation"]["purpose"]):
        raise ValueError("Score report changed its actual model, suite or protocol")
    scores = read_rows(path / "turn-scores.jsonl")
    if ([(s["case_id"], s["turn"], s["source_row_sha256"]) for s in scores]
            != [(r["case_id"], r["turn"], r["row_sha256"]) for r in rows]
            or report["metrics"] != summarize(cases, scores, section)):
        raise ValueError("Score summary differs from the bound actual turns")
    return report


def comparison(primary, context, regression, baseline_regression, output, human=None):
    p, c, g, b = [load_scores(path, section) for path, section in (
        (primary, "primary"), (context, "context"), (regression, "regression"), (baseline_regression, "regression"))]
    models = [digest(r["model_binding"]) for r in (p, c, g)]
    # Bind the physical base/adapter, not names assigned by a caller.
    identities = [digest({k: r["model_binding"].get(k) for k in ("base", "adapter")}) for r in (p, c, g)]
    if len(set(identities)) != 1 or len({r["binding"]["suite_sha256"] for r in (p, c, g)}) != 1:
        raise ValueError("Primary, context and regression scores must describe the same model and suite")
    if b["model_binding"].get("adapter") or b["model_binding"]["base"] != p["model_binding"]["base"]:
        raise ValueError("General regression baseline must be the same clean base model")
    suites = [verify_suite(r["suite"]) for r in (p, b)]
    if suites[0]["regression_sha256"] != suites[1]["regression_sha256"]:
        raise ValueError("General regression baselines use different cases")
    def decoding(r):
        return {k: v for k, v in r["protocol"].items() if k not in {
            "name", "cases", "purpose", "system_mode", "legacy_baseline_adapter_sha256"}}
    if decoding(g) != decoding(b):
        raise ValueError("General regression decoding differs from the baseline")
    review = None
    if human:
        manifest = verify_bundle(human)
        review = json.loads((Path(human) / "report.json").read_text())
        bundle = verify_bundle(review["bundle"])
        labels = json.loads((Path(human) / "labels.json").read_text())
        metrics = human_metrics(json.loads((Path(review["bundle"]) / "private-mapping.json").read_text()), labels)
        for key in ("candidate", "baseline"):
            source = Path(bundle[key + "_run"])
            verify_bundle(source)
            if file_hash(source / "manifest.json") != bundle[key + "_sha256"]:
                raise ValueError("Human comparison source changed")
        if (manifest.get("kind") != "no_identity_human_review_v1"
                or review["candidate_sha256"] != p["binding"]["run_sha256"]
                or review["bundle_sha256"] != file_hash(Path(review["bundle"]) / "manifest.json")
                or bundle["suite_sha256"] != p["binding"]["suite_sha256"]
                or review["labels_sha256"] != digest(labels)
                or any(review[k] != v for k, v in metrics.items())):
            raise ValueError("Human calibration belongs to another actual model run")
    result = {**acceptance_gates(p, c, g, b, review), "candidate_version": p["version"],
              "candidate_binding": p["model_binding"], "primary_metrics": p["metrics"], "context_metrics": c["metrics"],
              "model_binding_hashes": models, "human_review": review,
              "input_artifacts": {str(Path(x).resolve()): file_hash(Path(x) / "manifest.json")
                                  for x in (primary, context, regression, baseline_regression)},
              "promotion_performed": False}
    if Path(output).exists():
        raise ValueError("Acceptance reports are immutable")
    write_json(output, result)
    return result
