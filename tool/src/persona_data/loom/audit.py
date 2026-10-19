"""Read-only pilot checkpoints with actual Factory labels; never publish a dataset."""
from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from ..models import digest, now
from .contracts import BehaviorPack, DialogueRecord
from .generation import deterministic_checks
from .pilot import quota_slots
from .release import assert_isolation, factory_rows, statistics, supervision_statistics
from .store import write_json, write_rows


def teacher_statistics(store, recipe_id):
    """Deduplicate referenced calls; recorded inference durations are not batch wall time."""
    row = store.connection.execute("SELECT payload FROM objects WHERE kind='run_binding' AND id=?",
                                   (recipe_id,)).fetchone()
    fingerprint = json.loads(row[0])["id"] if row else None
    call_ids = set()
    kinds = ("generated", "reviewed", "accepted", "actor_style", "plan_provenance", "plan_fit",
             "plan_rejection", "review_provenance", "review_protocol_failure", "early_termination", "plan_reuse")
    for row in store.connection.execute("SELECT id,payload FROM objects WHERE kind IN ("
                                        + ",".join("?" for _ in kinds) + ")", kinds):
        item = json.loads(row["payload"])
        identifiers = [row["id"], *(item.get(k, "") for k in ("recipe_id", "plan_id", "slot_id", "record_id")),
                       item.get("plan", {}).get("id", "")]
        if not any(isinstance(i, str) and (i == recipe_id or i.startswith(recipe_id + ":")) for i in identifiers):
            continue
        call_ids.update(item.get("generation_call_ids", []))
        for value in (item.get("call_id"), item.get("source_review", {}).get("call_id")):
            if value:
                call_ids.add(value)
    purposes = defaultdict(lambda: {"calls": 0, "recorded_seconds": 0.0, "max_seconds": 0.0})
    bound = 0
    for row in store.connection.execute("SELECT id,payload FROM objects WHERE kind='teacher_call'"):
        in_run = bool(fingerprint and fingerprint in row["payload"])
        if row["id"] not in call_ids and not in_run:
            continue
        call = json.loads(row["payload"])
        duration = call.get("elapsed_seconds", 0.0)
        purpose = purposes[call["purpose"]]
        purpose["calls"] += 1
        purpose["recorded_seconds"] += duration
        purpose["max_seconds"] = max(purpose["max_seconds"], duration)
        bound += in_run
    return {"unique_calls": sum(p["calls"] for p in purposes.values()), "prompt_bound_to_run_calls": bound,
            "recorded_seconds": sum(p["recorded_seconds"] for p in purposes.values()), "by_purpose": dict(purposes),
            "measure": "recorded_unique_call_durations_including_referenced_cached_calls; not batch_wall_time",
            "failed_transport_duration_included": False}


def audit_pilot(store, recipe, target_count=12, factory_python=None, model=None, output=None):
    if not recipe.pilot:
        raise ValueError("Audit requires an explicit pilot recipe")
    slots = quota_slots(recipe)
    if not 1 <= target_count <= len(slots):
        raise ValueError("Audit target must be between one and the recipe's logical dialogue count")
    if bool(factory_python) != bool(model):
        raise ValueError("Provide both Factory Python and model")
    target_ids = [s["id"] for s in slots[:target_count]]
    accepted = {r["plan"]["id"]: r for r in store.objects("accepted")}
    logical = [DialogueRecord.model_validate(accepted[i]) for i in target_ids if i in accepted]
    expected = {s["id"]: s for s in slots[:target_count]}
    for r in logical:
        if any(getattr(r.plan, k) != expected[r.plan.id][k]
               for k in ("split", "category", "turns", "family", "history_skill")):
            raise ValueError("Logical dialogue differs from its planned checkpoint slot")
    segments = {r["plan_id"]: r["record_ids"] for r in store.objects("accepted_segments")}
    records = [p for r in logical for p in (
        [DialogueRecord.model_validate(store.get("reviewed", i)) for i in segments[r.plan.id]]
        if r.plan.id in segments else [r])]
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    binding = store.get("run_binding", recipe.id) if logical else None
    reviews = []
    for r in {r.id: r for r in [*logical, *records]}.values():
        if r.plan.run_fingerprint != binding["id"]:
            raise ValueError("Audit found a dialogue from another run")
        if not r.reviews or not all(v.accepted for v in r.reviews):
            raise ValueError("An accepted dialogue has a failed or missing review")
        if not r.failure_case_ids and r.supervised_assistant_indices != list(range(r.plan.turns)):
            raise ValueError("Normal dialogues must supervise every assistant turn")
        errors = deterministic_checks(r, pack, store)
        if errors:
            raise ValueError("Accepted dialogue violates its behavior pack: " + ", ".join(errors))
        audit = store.get("turn_review", r.id)
        if audit["record_sha256"] != digest(r.model_copy(update={"reviews": r.reviews[:-1]}).model_dump(mode="json")):
            raise ValueError("Turn review is bound to different dialogue content")
        if [t["assistant_index"] for t in audit["turns"]] != list(range(r.plan.turns)):
            raise ValueError("Turn review omitted or duplicated assistant turns")
        for i in r.supervised_assistant_indices:
            if not all(audit["turns"][i][k] for k in (
                "factual_support", "reaction_fit", "body_style", "continuity", "customization",
                "chinese_naturalness", "responsive", "memory_consistency")):
                raise ValueError("A supervised turn failed review")
        reviews.append({"record_id": r.id, **audit})
    isolation = assert_isolation(logical, store)
    assert_isolation(records, store)
    lengths, count_text, encoded = None, None, None
    if records and factory_python:
        from .tokenization import counts, record_counts
        text_counts, lengths = record_counts(factory_python, model, records)
        count_text = text_counts.__getitem__
        actual_rows = [{"id": row["sample_id"], "messages": row["messages"], "supervision": row["supervision"]}
                       for r in records for row in factory_rows(r)]
        encoded = counts(factory_python, model, records=actual_rows)
        audits = encoded.get("records", [])
        if (not encoded.get("labels_verified") or len(audits) != len(actual_rows)
                or {r["id"] for r in audits} != {r["id"] for r in actual_rows}
                or any(r["tokens"] > recipe.cutoff_len or r["supervised_tokens"] <= 0 for r in audits)
                or any(n > recipe.cutoff_len for n in lengths.values())):
            raise ValueError("Actual Factory label/length audit failed")
        encoded.update(no_truncation=True, template="qwen3_5", enable_thinking=False)
    missing = [i for i in target_ids if i not in accepted]
    outcomes = [r for r in store.objects("attempt_outcome") if r["plan_id"] in target_ids]
    failures = [r for r in store.objects("technical_failure") if r["plan_id"] in target_ids]
    issues = [r for r in store.objects("quality_issue") if r["recipe_id"] == recipe.id
              and r.get("release_blocking") and r.get("status") == "open"]
    report = {"recorded_at": now(), "recipe_id": recipe.id, "target_logical_dialogues": target_count,
              "logical_dialogues": len(logical), "training_segments": len(records), "missing_slots": missing,
              "checkpoint_complete": not missing and not issues, "factory_labels_verified": encoded is not None,
              "milestone": target_count in {12, 24, 60, 120},
              "ready_to_expand": not missing and not issues and encoded is not None and target_count in {12, 24, 60},
              "ready_for_release_checks": not missing and not issues and encoded is not None and target_count == 120,
              "dataset_release": False,
              "training_ready": False, "actual_tokens": lengths, "isolation": isolation,
              "logical_supervision": supervision_statistics(logical), "statistics": statistics(records, count_text),
              "semantic_rejections": sum(r["status"] == "rejected" for r in outcomes),
              "technical_failures": len(failures),
              "planning_technical_failures": sum(r["recipe_id"] == recipe.id
                                                 for r in store.objects("planning_technical_failure")),
              "teacher_usage": teacher_statistics(store, recipe.id),
              "open_quality_issues": issues,
              "same_source_judge": any(v.same_source_judge for r in logical for v in r.reviews),
              "human_calibrated": False}
    if output:
        output = Path(output)
        if output.exists():
            raise ValueError("Audit snapshots are immutable; choose a new directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".pilot-audit-", dir=output.parent))
        try:
            write_rows(stage / "conversations.jsonl", logical)
            write_rows(stage / "training-segments.jsonl", records)
            write_rows(stage / "turn-reviews.jsonl", reviews)
            write_rows(stage / "outcomes.jsonl", outcomes)
            write_rows(stage / "technical-failures.jsonl", failures)
            write_rows(stage / "quality-issues.jsonl", issues)
            if encoded is not None:
                write_json(stage / "factory-labels.json", encoded)
            write_json(stage / "report.json", report)
            stage.rename(output)
        except Exception:
            shutil.rmtree(stage)
            raise
    return report
