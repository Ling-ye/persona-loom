"""Explicit admission for a small pilot SFT, independent of expansion approval."""
from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import yaml

from ..models import digest, now
from .contracts import AgentContext, BehaviorPack, DialogueRecord, Recipe
from .release import assert_isolation, factory_rows, supervision_statistics, turn_bucket, verify_release
from .store import file_hash, read_rows, write_json
from .training import native_recipe
from .user_style import validate_feedback_profile

QUOTAS = {
    "train": {"alignment": 20, "knowledge": 20, "reaction": 30, "memory": 20, "general": 10},
    "validation": {"alignment": 4, "knowledge": 4, "reaction": 6, "memory": 4, "general": 2},
}
LENGTHS = {"train": {"1": 20, "2-6": 60, "7-12": 20}, "validation": {"1": 4, "2-6": 12, "7-12": 4}}


@contextmanager
def artifact_stage(output):
    output = Path(output)
    if output.exists():
        raise ValueError("Completed diagnostic artifacts are immutable")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".diagnostic-", dir=output.parent))
    try:
        yield stage
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != sha:
            raise ValueError("Bundle hash mismatch: " + name)
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
              and not any(part.startswith(".") for part in p.relative_to(root).parts)} - {"manifest.json"}
    if actual != set(manifest["files"]):
        raise ValueError("Bundle file set changed")
    if "content_sha256" in manifest:
        from .store import factory_digest
        if factory_digest(manifest["files"]) != manifest["content_sha256"]:
            raise ValueError("Invalid Factory manifest digest")
    return manifest


def pilot_inputs(release):
    release = Path(release)
    manifest = verify_release(release)
    recipe = Recipe.model_validate_json((release / "recipe.json").read_text(encoding="utf-8"))
    pack = BehaviorPack.model_validate_json((release / "behavior.json").read_text(encoding="utf-8"))
    if (not manifest.complete or manifest.counts != {"train": 100, "validation": 20}
            or recipe.targets != manifest.counts or not recipe.pilot or recipe.cutoff_len != 4096
            or manifest.recipe_sha256 != digest(recipe.model_dump()) or pack.fingerprint != manifest.behavior_sha256):
        raise ValueError("Diagnostic SFT requires the complete, bound 100/20 pilot")
    logical = [DialogueRecord.model_validate(r) for r in read_rows(release / "conversations.jsonl")]
    records = [DialogueRecord.model_validate(r) for r in read_rows(release / "dialogues.jsonl")]
    binding = json.loads((release / "run-binding.json").read_text(encoding="utf-8"))
    for split, counts in QUOTAS.items():
        items = [r for r in logical if r.plan.split == split]
        if (Counter(r.plan.category for r in items) != counts
                or Counter(turn_bucket(r.plan.turns) for r in items) != LENGTHS[split]):
            raise ValueError("Pilot category/length quotas are incomplete")
    if len(logical) != 120 or len({r.plan.id for r in logical}) != 120:
        raise ValueError("Pilot must contain 120 distinct logical conversations")
    reviews = {r["record_id"]: r for r in read_rows(release / "turn-reviews.jsonl")}
    for r in [*logical, *records]:
        if (r.plan.run_fingerprint != binding["id"] or r.plan.behavior_sha256 != pack.fingerprint
                or r.persona_sha256 != manifest.persona_sha256 or not r.reviews
                or not all(v.accepted for v in r.reviews)):
            raise ValueError("Mixed run or missing/failed review")
        if r.failure_case_ids or r.supervised_assistant_indices != list(range(r.plan.turns)):
            raise ValueError("This pilot must supervise all ordinary assistant turns")
        audit = reviews.get(r.id, {})
        if (audit.get("record_sha256") != digest(r.model_copy(update={"reviews": r.reviews[:-1]}).model_dump(mode="json"))
                or [t["assistant_index"] for t in audit.get("turns", [])] != list(range(r.plan.turns))):
            raise ValueError("Per-turn review is missing or belongs to another candidate")
        if not all(t[k] for t in audit["turns"] for k in (
                "factual_support", "reaction_fit", "body_style", "continuity", "customization",
                "chinese_naturalness", "responsive", "memory_consistency")):
            raise ValueError("A supervised reply failed its per-turn review")
    assert_isolation(logical)
    assert_isolation(records)
    rows = [row for r in records for row in factory_rows(r)]
    actual = read_rows(release / "records.jsonl")
    if rows != actual:
        raise ValueError("Exported training rows differ from reviewed conversations")
    labels = json.loads((release / "factory-labels.json").read_text(encoding="utf-8"))
    if (not labels.get("labels_verified") or not labels.get("no_truncation")
            or labels.get("template") != "qwen3_5" or labels.get("enable_thinking") is not False
            or len(labels.get("records", [])) != len(rows)
            or {r["id"] for r in labels["records"]} != {r["sample_id"] for r in rows}
            or any(r["tokens"] > 4096 or r["supervised_tokens"] <= 0 or r["supervision"] != "all_assistant"
                   for r in labels["records"])):
        raise ValueError("Actual Factory label/length audit is incomplete")
    supervision = supervision_statistics(records)
    for split in QUOTAS:
        if not supervision["by_split"][split]["exported_turn_buckets"]["7-12"]:
            raise ValueError("Long multi-turn sequences are required in both splits")
    return manifest, recipe, pack, logical, records, labels


def diagnostic_admission(store, release, suite, feedback):
    release, suite, feedback = map(Path, (release, suite, feedback))
    manifest, recipe, pack, logical, records, labels = pilot_inputs(release)
    from .pilot_release import validate_pilot_release
    validate_pilot_release(store, recipe, logical, records, manifest.statistics["conversation_tokens"])
    if store.get("run_binding", recipe.id) != json.loads((release / "run-binding.json").read_text()):
        raise ValueError("Release does not belong to this workspace")
    feedback_manifest = verify_bundle(feedback)
    report = json.loads((feedback / "report.json").read_text(encoding="utf-8"))
    if (not report.get("selection_complete") or report["summary"]["pairs"] != 40
            or report["multi_turn"] != {"reviewed": 8, "accepted": 8} or pack.user_style is None):
        raise ValueError("The source pilot human selections and explicit style feedback are required")
    if feedback_manifest["release_manifest_sha256"] != report["binding"]["release_manifest_sha256"]:
        raise ValueError("Feedback source release differs")
    validate_feedback_profile(pack.user_style, file_hash(feedback / "manifest.json"),
                              {r["id"]: r for r in read_rows(feedback / "cases.jsonl")})
    development = verify_bundle(suite)
    if (development.get("kind") != "pilot_development" or development.get("purpose") != "development"
            or development.get("release_manifest_sha256") != file_hash(release / "manifest.json")
            or development.get("behavior_sha256") != pack.fingerprint or development.get("cases") != 24
            or len(read_rows(suite / "cases.jsonl")) != 24):
        raise ValueError("An explicit 24-case development suite bound to this release is required")
    validate_development_cases(read_rows(suite / "cases.jsonl"), logical, pack)
    return {
        "kind": "pilot_diagnostic_admission", "recorded_at": now(),
        "release_manifest_sha256": file_hash(release / "manifest.json"), "behavior_sha256": pack.fingerprint,
        "feedback_manifest_sha256": file_hash(feedback / "manifest.json"),
        "human_reviewed_source_release_sha256": report["binding"]["release_manifest_sha256"],
        "development_manifest_sha256": file_hash(suite / "manifest.json"),
        "human_selection_complete": True, "new_release_human_review_complete": False,
        "machine_judge_calibrated": False, "diagnostic_training_allowed": True,
        "approved_for_expansion": False, "model_accepted": False,
        "factory_labels_sha256": file_hash(release / "factory-labels.json"),
        "multi_turn_supervision": supervision_statistics(records),
        "maximum_encoded_tokens": max(r["tokens"] for r in labels["records"]),
        "purpose": "Small pilot SFT and development diagnosis authorized by the user; not formal expansion",
    }


def validate_development_cases(cases, logical, pack):
    """Reject mixed rules, missing scenarios and future memories before GPU admission."""
    plans = {r.plan.id: r.plan for r in logical if r.plan.split == "validation"}
    seen, ids, cross = set(), set(), 0
    for case in cases:
        users, checks = case.get("users", []), case.get("checks", [])
        if (not isinstance(case.get("id"), str) or case["id"] in ids or not users
                or len(users) != len(checks) or any(not isinstance(v, str) or not v.strip() for v in [*users, *checks])
                or case.get("purpose") != "development" or case.get("human_verified") is not False
                or case.get("behavior_sha256") != pack.fingerprint
                or BehaviorPack.model_validate(case["behavior_pack"]).fingerprint != pack.fingerprint
                or "answers" in case):
            raise ValueError("Invalid or mixed development cases")
        ids.add(case["id"])
        sessions = case.get("sessions", [])
        starts = [s["start_turn"] for s in sessions]
        if not starts or starts != sorted(set(starts)) or starts[0] != 0 or starts[-1] >= len(users):
            raise ValueError("Invalid development session boundaries")
        for session in sessions:
            AgentContext.model_validate(session["context"])
            if any(type(t) is not int or not 0 <= t < session["start_turn"]
                   for t in session.get("memory_from_turns", [])):
                raise ValueError("Development memory contains a future turn")
        source_id = case.get("source_plan_id")
        if source_id:
            plan = plans.get(source_id)
            if (plan is None or source_id in seen or len(users) != plan.turns or len(sessions) != 1
                    or case.get("reference_replies_used") is not False
                    or case.get("source_category") != plan.category
                    or case.get("category") != {"alignment": "speech", "general": "reaction"}.get(plan.category, plan.category)):
                raise ValueError("Development scripts must cover each held-out pilot plan once")
            seen.add(source_id)
        else:
            if (case.get("construction") != "authored_cross_session_development" or case["category"] != "memory"
                    or starts != [0, 4, 8] or len(users) != 12):
                raise ValueError("Four twelve-turn cross-session probes are required")
            cross += 1
    if seen != set(plans) or cross != 4 or len(cases) != 24:
        raise ValueError("Development coverage differs from the approved 20+4 protocol")


def write_pilot_experiments(store, release, factory_root, model, suite, output, feedback):
    release, factory_root, model, suite, output = [Path(p).resolve() for p in (release, factory_root, model, suite, output)]
    if output.exists():
        raise ValueError("Experiment configurations are immutable")
    admission = diagnostic_admission(store, release, suite, feedback)
    pack = BehaviorPack.model_validate_json((release / "behavior.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pilot-experiments-", dir=output.parent))
    try:
        def save(name, value):
            (stage / name).write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
        save("runtime.yaml", {"factory_root": str(factory_root), "training_python": str(factory_root / ".venv/bin/python"),
            "gpu_lock": str(factory_root.parent / "llm-training-assets/artifacts/gpu.lock"), "tracking": "none"})
        save("data.yaml", {"name": release.name, "stage": "sft", "seed": 42,
            "sources": [{"path": str(release / "records.jsonl"), "format": "persona_records", "kind": "synthetic",
                         "provenance": str(release / "manifest.json")}],
            "targets": dict(Counter(r["split"] for r in read_rows(release / "records.jsonl")))})
        from .context import IDENTITY, render
        from .contracts import AgentContext
        save("character.yaml", {"id": "isekaijoucho", "identity": "ヰ世界情緒", "language": "zh",
            "short_prompt": IDENTITY, "full_prompt": render(AgentContext(), pack=pack, mode="full").content,
            "rules": [{"id": "self_reference", "kind": "contains_any", "values": ["ヰヰ"], "threshold": 1.0}]})
        for mode in ("short", "full"):
            save(f"evaluation-{mode}.yaml", {"name": "r15-pilot-development-" + mode,
                "cases": str(suite / "cases.jsonl"), "purpose": "development", "system_mode": mode,
                "seed": 42, "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 512, "expected_cases": 24})
        save("evaluation-general.yaml", {"name": "r15-pilot-general", "cases": str(suite / "general.jsonl"),
            "purpose": "development", "system_mode": "empty", "seed": 42, "temperature": 0.0,
            "top_p": 1.0, "max_new_tokens": 48, "expected_cases": 12})
        for tag, lr in (("lr5e-5", 5e-5), ("lr1e-4", 1e-4)):
            run = factory_root.parent / "llm-training-assets/artifacts/runs" / (release.name + "-diagnostic-" + tag)
            save(tag + ".native.yaml", native_recipe(model, run, lr))
            base = {"name": run.name, "workspace": str(run.parent.parent), "runtime": "runtime.yaml",
                    "data": "data.yaml", "training": tag + ".native.yaml", "character": "character.yaml"}
            for mode in ("short", "full", "general"):
                save(tag + ("" if mode == "short" else "-" + mode) + ".yaml",
                     {**base, "evaluation": f"evaluation-{mode}.yaml"})
        write_json(stage / "admission.json", admission)
        write_json(stage / "binding.json", {**admission, "fresh_adapter": True,
            "status": "awaiting_factory_import_label_audit_and_gpu_preflight"})
        write_json(stage / "manifest.json", {"kind": "pilot_diagnostic_experiments",
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    store.put("pilot_diagnostic_admission", digest(admission), admission)
    return {"output": str(output), "experiments": ["lr5e-5.yaml", "lr1e-4.yaml"],
            "diagnostic_training_allowed": True, "approved_for_expansion": False}
