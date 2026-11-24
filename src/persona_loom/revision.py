"""Reuse the verified prefix of a run when revising its inputs."""
from __future__ import annotations

import json
import shutil
import sqlite3
import uuid

from persona_data.loom.store import Store, read_rows, write_json
from persona_data.models import now

from .contracts import STAGES, ApprovalRecord, RunSpec, StageResult
from .state import artifact_hashes, result_fingerprint

STAGE_INPUTS = {
    "identify": {"character", "role_id", "dataset_id", "use_role_pack", "teacher_backend", "world", "aliases", "teacher_model", "supplement_web", "search_rounds", "max_pages"},
    "research": {"sources", "source_entries", "excluded_sources", "search_model", "canon_cutoff", "language", "interlocutor",
                 "model", "revision", "template", "eval_cases_per_split", "parent_dataset_id", "build_mode", "search_policy"},
    "pilot": {"pilot_count", "seed"},
    "dataset": {"train_count", "validation_count"},
    "prepare": {"parent_version", "branch", "cutoff_len", "epochs", "learning_rate", "effective_batch",
                "lora_rank", "lora_alpha", "factory_root", "training_python"},
}
BUDGET_INPUTS = {"request_limit", "token_limit", "output_token_limit"}
SHARED_ARTIFACT_STAGES = {"prepare", "train"}
CORPUS_INPUT_KINDS = {"source_package", "source", "evidence", "character", "behavior", "persona"}


def reuse_prefix(store, parent, stop, first=0):
    reused = []
    for i, stage in enumerate(STAGES[first:stop],start=first):
        saved = parent["results"].get(stage)
        approval = parent["approvals"].get(stage)
        if not saved or (not approval and not (i == parent["stage"] and parent["status"] == "awaiting_approval")):
            break
        result = StageResult.model_validate(saved["result"])
        source = store.artifact_directory(parent, stage)
        try:
            hashes = artifact_hashes(source, result)
            if stage == "research" and "corpus_inputs" in result.artifacts:
                from .dataflow import verify_corpus

                verify_corpus(source)
        except (OSError, ValueError, sqlite3.Error):
            break
        expected = result_fingerprint(parent["spec"], result, hashes)
        if expected != saved["fingerprint"] or (approval and expected != approval["fingerprint"]):
            break
        reused.append((result, source, hashes, expected, approval))
    return reused


def copy_artifacts(source, target, result):
    for relative in result.artifacts.values():
        old, new = source / relative, target / relative
        if old.name == "manifest.json":
            shutil.copytree(old.parent, new.parent, dirs_exist_ok=True)
        else:
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, new)


def copy_corpus(source, target, stages, resume_generation):
    if not (source / "corpus/loom.sqlite").is_file() or "research" not in stages:
        return
    with Store(source / "corpus", read_only=True) as original, Store(target / "corpus") as snapshot:
        original.connection.backup(snapshot.connection)
        approved_file = "dialogues.jsonl" if "dataset" in stages else "pilot.jsonl" if "pilot" in stages else None
        kept = set()
        if approved_file:
            for record in read_rows(target / approved_file):
                plan = record["plan"]
                if snapshot.get("accepted", plan["id"]) != record or snapshot.get("plan", plan["id"]) != plan:
                    raise ValueError("样本数据库与阶段对话文件不一致。")
                kept.add(plan["id"])
        if "dataset" in stages or resume_generation:
            return
        with snapshot.connection as db:
            if "pilot" in stages:
                # Only the audited pilot belongs in the next dataset. Older receipts remain available
                # for provenance, but inactive plan IDs are excluded from generation and the dashboard.
                extra = [(r[0],) for r in db.execute("SELECT id FROM objects WHERE kind='plan'") if r[0] not in kept]
                db.executemany("DELETE FROM objects WHERE kind IN ('plan','accepted') AND id=?", extra)
            else:
                marks = ",".join("?" for _ in CORPUS_INPUT_KINDS)
                db.execute(f"DELETE FROM objects WHERE kind NOT IN ({marks})", sorted(CORPUS_INPUT_KINDS))
                db.execute("DELETE FROM stages")
            db.execute("DELETE FROM evaluation_usage")


def copy_evaluation(source, target, *, complete):
    from lf_tools.artifacts import verify

    # Copy completed inference receipts so a budget-only revision does not repeat GPU inference.
    folders = ["result-development", "result-heldout"]
    if complete:
        folders.extend(["previous-on-current-protocol", "comparison"])
    for name in folders:
        if (source / name / "manifest.json").is_file():
            verify(source / name)
            shutil.copytree(source / name, target / name)
    marker = source / "evaluation-judging-revision.json"
    if marker.is_file():
        shutil.copyfile(marker, target / marker.name)


def revise_run(store, run_id, updates):
    if not isinstance(updates, dict):
        raise ValueError("修订内容必须是 JSON 对象。")  # noqa: TRY004 - invalid form input
    parent = store.get(run_id)
    if parent["status"] == "running":
        raise ValueError("请先等待或取消当前运行。")
    previous_spec = RunSpec.stored(parent["spec"]).model_dump(mode="json")
    if "kind" in updates and updates["kind"] != previous_spec["kind"]:
        raise ValueError("修订任务需保留原任务种类。")
    spec = RunSpec.model_validate({**previous_spec, **updates})
    spec_data = spec.model_dump(mode="json")
    changed = {key for key in spec_data if spec_data[key] != previous_spec[key]}
    # Unknown future inputs conservatively invalidate the first stage.
    assigned = set().union(BUDGET_INPUTS, *STAGE_INPUTS.values())
    stop = 0 if changed - assigned else next(
        (STAGES.index(stage) for stage, fields in STAGE_INPUTS.items() if changed & fields), STAGES.index("package")
    )
    frozen = parent["results"].get("research", {}).get("result", {}).get("artifacts", {})
    if "blueprint" in frozen and not parent["spec"].get("dataset_id") and changed & {"seed", "train_count", "validation_count", "pilot_count"}:
        stop = min(stop, STAGES.index("research"))
    first = (STAGES.index("prepare") if spec.kind == "training" else
             STAGES.index("research") if spec.kind == "dataset" and (spec.world or spec.build_mode == "auto")
             and "identify" not in parent["results"] else 0)
    terminal = {"dataset":"dataset","training":"train"}.get(spec.kind)
    if terminal:
        stop = min(stop,STAGES.index(terminal))
    prefix = reuse_prefix(store, parent, max(first,stop), first)
    pending_confirmation = bool(prefix and prefix[-1][-1] is None)
    next_stage = first + len(prefix) - int(pending_confirmation)
    status = "awaiting_approval" if pending_confirmation else "pending"
    stages = {result.stage for result, *_ in prefix}
    unchanged_active = next_stage == parent["stage"] < stop and not pending_confirmation
    resume_generation = unchanged_active and STAGES[next_stage] in {"pilot", "dataset"}
    source = store.directory(run_id)
    child = uuid.uuid4().hex
    target = store.directory(child)
    target.mkdir(parents=True, exist_ok=False)
    try:
        write_json(target / "spec.json", spec)
        entries = []
        for result, origin, hashes, expected, approval in prefix:
            shared = result.stage in SHARED_ARTIFACT_STAGES
            if not shared:
                copy_artifacts(origin, target, result)
                if artifact_hashes(target, result) != hashes:
                    raise ValueError(f"复用时 {result.stage} 的产物发生变化，请重试。")
            fingerprint = result_fingerprint(spec_data, result, hashes)
            inherited_approval = None if not approval else ApprovalRecord(
                run_id=child, stage=result.stage, fingerprint=fingerprint,
                accepted_at=approval["accepted_at"], actor=approval["actor"],
            )
            entries.append((result, fingerprint, expected, origin.name if shared else None, inherited_approval))
        copy_corpus(source, target, stages, resume_generation)
        if (target / "corpus-inputs.json").is_file():
            from .dataflow import verify_corpus

            verify_corpus(target)
        if "evaluate" in stages or (unchanged_active and STAGES[next_stage] == "evaluate"):
            copy_evaluation(source, target, complete="evaluate" in stages)
        for kind in ("cache", "search"):
            cache = source / "api" / kind
            if cache.is_dir():
                shutil.copytree(cache, target / "api" / kind)
        with store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            current = store.get(run_id)
            if any(current[key] != parent[key] for key in ("status", "stage", "results", "approvals", "lease")):
                raise ValueError("原任务状态已变化，请刷新后重新修订。")
            db.execute("INSERT INTO runs(id,spec,stage,status,created,parent_id) VALUES(?,?,?,?,?,?)",
                       (child, spec.model_dump_json(), next_stage, status, now(), run_id))
            for result, fingerprint, expected, artifact_run_id, approval in entries:
                db.execute("INSERT INTO results VALUES(?,?,?,?)",
                           (child, result.stage, result.model_dump_json(), fingerprint))
                db.execute("INSERT INTO reused_stages VALUES(?,?,?,?,?)",
                           (child, result.stage, run_id, expected, artifact_run_id))
                if approval:
                    db.execute("INSERT INTO approvals VALUES(?,?,?)",
                               (child, result.stage, approval.model_dump_json()))
            db.execute("INSERT INTO events(run_id,at,kind,payload) VALUES(?,?,?,?)", (
                child, now(), "revised", json.dumps({"parent_id": run_id, "changed_fields": sorted(changed),
                    "reused_stages": [r.stage for r, *_ in entries], "stage": STAGES[next_stage]}),
            ))
    except BaseException:
        # Only the unpublished directory created above is removed on rollback.
        shutil.rmtree(target)
        raise
    return child
