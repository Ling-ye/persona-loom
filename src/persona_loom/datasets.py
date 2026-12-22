"""Reviewed dataset versions can be selected across bases; every import rechecks its audit trail."""

import shutil
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from lf_tools.data import overlap_report
from lf_tools.evaluation import validate_cases
from persona_data.loom.contracts import DialogueRecord
from persona_data.loom.release import factory_rows
from persona_data.loom.store import file_hash, read_rows, write_json, write_rows
from persona_data.models import digest

from .catalog import Catalog, load_json, packed
from .dataset_storage import open_files
from .contracts import StageResult

SPLITS = ("train", "validation")
EVAL_SPLITS = ("development", "heldout")


def split_records(root):
    rows = read_rows(root / "records.jsonl")
    for split in SPLITS:
        write_rows(root / f"{split}.jsonl", [r for r in rows if r["split"] == split])


def validate_question_audit(paths, dialogues):
    keys = {"blueprint", "question_audit"} & paths.keys()
    if not keys:
        return
    if len(keys) != 2:
        raise ValueError("新版数据集缺少冻结设计或独立审题回执。")
    blueprint, audit = load_json(paths["blueprint"]), load_json(paths["question_audit"])
    validate_slots(blueprint, audit, dialogues)


def validate_slots(blueprint, audit, dialogues):
    slots = {s["slot"]: s for s in audit["slots"]}
    if (not blueprint["ready"] or audit["target"] != len(dialogues) or audit["accepted"] != len(dialogues)
            or len(slots) != len(dialogues) or len(slots) != len(audit["slots"])):
        raise ValueError("设计或审核回执与导出对话数量不符。")
    for record in dialogues:
        slot = slots.get(record.plan.id)
        if (not slot or slot.get("result") != "accepted" or slot["record_id"] != record.id
                or slot["split"] != record.plan.split or slot["opening"] != record.messages[0].content
                or set(slot["evidence_ids"]) != set(record.plan.evidence_ids)
                or not slot["screenings"] or not slot["screenings"][-1]["accepted"]
                or not slot["screenings"][-1]["review_call"] or not slot.get("review_call")):
            raise ValueError(f"题卡、独立审核或首轮题面与已接纳样本不符 {record.id}")
        protocol = audit.get("semantic_overlap_protocol")
        if protocol:
            guard = slot["screenings"][-1].get("semantic_overlap", {})
            if (guard.get("protocol") != protocol or guard.get("status") != "clear"
                    or guard.get("selected_ids") != guard.get("checked_ids") or guard.get("matches") != []):
                raise ValueError(f"缺少完整通过的题面隔离回执 {record.id}")
        findings = slot["criterion_findings"]
        if sorted(f["criterion_index"] for f in findings) != list(range(len(slot["success_criteria"]))):
            raise ValueError(f"评分维度缺失 {record.id}")
        for finding in findings:
            idx = finding["message_index"]
            if (not finding["demonstrated"] or not 0 <= idx < len(record.messages) or not finding["quote"]
                    or finding["quote"] not in record.messages[idx].content):
                raise ValueError(f"评分引文与实际对话不符 {record.id}")


def export_sample(record, receipt=None):
    rows = factory_rows(record)
    if receipt and receipt["kind"] == "sealed_recording":
        for row in rows:
            row.update(kind="recorded", supervision="last_assistant",
                       review={"accepted": True, "reason": receipt["reason"],
                               "source_version": receipt["source_version"]})
    if receipt and receipt["kind"] == "human":
        for row in rows:
            row.update(human_reviewed=True, review={"accepted": True, "reason": "用户保存的人工修改",
                                                    "source_version": receipt["source_version"]})
    return rows


def validate_recording(record, receipt, evidence):
    target = {"id": record.id, "messages": [m.model_dump() for m in record.messages],
              "supervision": "last_assistant"}
    if (record.supervised_assistant_indices != [record.plan.turns - 1]
            or not receipt.get("reason") or not receipt.get("source_version")
            or receipt["source_version"] != record.plan.behavior_sha256
            or receipt.get("target_sha256") != digest(target)
            or len(record.plan.evidence_ids) != record.plan.turns):
        raise ValueError(f"封存实录的来源或监督目标不符 {record.id}")
    for i, key in enumerate(record.plan.evidence_ids):
        item = evidence.get(key, {})
        if (item.get("source_type") != "recording" or not item.get("source_sha256")
                or not item.get("version_id") or item.get("quote") != record.messages[2*i+1].content
                or item.get("preceding_question") != record.messages[2*i].content):
            raise ValueError(f"封存实录与逐轮证据不符 {key}")


def validate_rows(paths, role_ids):
    rows = read_rows(paths["records"])
    dialogues = [DialogueRecord.model_validate(r) for r in read_rows(paths["dialogues"])]
    validate_question_audit(paths, dialogues)
    counts = Counter(r.plan.split for r in dialogues)
    if set(counts) != set(SPLITS) or len({r.id for r in dialogues}) != len(dialogues):
        raise ValueError("数据集必须包含独立的训练和验证对话。")
    groups = dict(load_json(paths["splits"]))
    evidence_rows = (
        load_json(paths["research"])["evidence"] if "research" in paths else read_rows(paths["evidence"])
    )
    evidence = {r["id"]: r for r in evidence_rows}
    from persona_data.loom.release import assert_isolation

    assert_isolation(dialogues)
    external_reviews = (
        {r["record_id"]: r for r in read_rows(paths["reviews"])} if "reviews" in paths else None
    )
    receipts = load_json(paths["receipts"])["samples"] if "receipts" in paths else None
    if receipts is not None and set(receipts) != {r.id for r in dialogues}:
        raise ValueError("版本回执与样本清单不一致。")
    exports = {}
    for r in dialogues:
        receipt = receipts[r.id] if receipts is not None else None
        if receipt and receipt["digest"] != digest(r.model_dump(mode="json")):
            raise ValueError("样本内容与版本回执不符。")
        sealed = bool(receipt and receipt["kind"] == "sealed_recording")
        if sealed:
            validate_recording(r, receipt, evidence)
        human = bool(receipt and receipt["kind"] == "human" and receipt.get("source_version"))
        if (
            r.plan.character_id not in role_ids
            or (not human and not sealed and not r.reviews)
            or not all(review.accepted for review in r.reviews)
            or r.plan.input_policy != "no_identity_v1"
            or any(m.role not in {"user", "assistant"} for m in r.messages)
        ):
            raise ValueError(f"角色、审核或空 system 约束不符 {r.id}")
        for key in r.plan.evidence_ids:
            item = evidence.get(key)
            if not item or item["split"] != r.plan.split or item["status"] != "eligible":
                raise ValueError(f"证据分区或审核状态不符 {key}")
        if external_reviews is not None:
            review = external_reviews.get(r.id)
            if not review or not review.get("call_id") or len(review["turns"]) != r.plan.turns:
                raise ValueError(f"历史独立逐轮审核缺失 {r.id}")
        for group in r.plan.group_ids:
            if groups.setdefault(group, r.plan.split) != r.plan.split:
                raise ValueError(f"来源跨分区 {group}")
        for exported in export_sample(r, receipt):
            exports[exported["sample_id"]] = exported
    # Compare against the audited dialogue, including the supervision mask and the review.
    if len(rows) != len(exports) or len({r["sample_id"] for r in rows}) != len(rows) or any(exports.get(r["sample_id"]) != r for r in rows):
        raise ValueError("训练记录与已审核对话、监督目标或审核回执不一致。")
    cases = [c for split in EVAL_SPLITS for c in read_rows(paths[split])]
    validate_cases(cases)
    overlap_report(
        [{**r, "id": r["sample_id"]} for r in rows]
        + [
            {
                "id": c["id"],
                "split": "test",
                "group_id": c["group_id"],
                "messages": [{"role": "user", "content": u} for u in c["users"]],
            }
            for c in cases
        ]
    )
    return dict(counts)


def describe(role, name, paths, role_ids, approval):
    paths = {k: Path(p).resolve() for k, p in paths.items()}
    counts = validate_rows(paths, set(role_ids))
    hashes = {k: file_hash(p) for k, p in paths.items()}
    return {
        "id": digest([role, hashes, approval]),
        "role": role,
        "name": name,
        "counts": counts,
        "hashes": hashes,
        "paths": {k: str(p) for k, p in paths.items()},
        "character_ids": sorted(role_ids),
        "approval": approval,
    }


def run_dataset(catalog, row, fingerprint):
    root = catalog.store.artifact_directory(row, "dataset")
    research = catalog.store.artifact_directory(row, "research")
    protocol = catalog.store.artifact_directory(row, "pilot") if row["spec"].get("kind") == "dataset" else research
    paths = {
        "records": root / "records.jsonl",
        "dialogues": root / "dialogues.jsonl",
        "research": research / "research.json",
        "splits": research / "source-splits.json",
        **{s: protocol / "evaluation" / (s + ".jsonl") for s in EVAL_SPLITS},
    }
    for stage, key, location in (("research", "blueprint", research), ("dataset", "question_audit", root)):
        artifact = row["results"][stage]["result"]["artifacts"].get(key)
        if artifact:
            paths[key] = location / artifact
    character_id = load_json(protocol / "corpus-ready.json")["character_id"]
    return describe(
        catalog.role_for_spec(row["spec"]), "工作台 " + root.name[:8], paths, [character_id], fingerprint
    )


def put_dataset(db, value):
    db.execute("INSERT OR IGNORE INTO datasets VALUES(?,?,?)", (value["id"], value["role"], packed(value)))


@contextmanager
def checked_paths(value):
    with open_files(value["paths"], value["hashes"]) as paths:
        validate_rows(paths, set(value["character_ids"]))
        yield paths


def materialize_protocol(root, value, paths=None):
    if paths is None:
        with checked_paths(value) as paths:
            return materialize_protocol(root, value, paths)
    if "research" in paths:
        research = load_json(paths["research"])
    else:
        research = {
            "character": load_json(paths["character"]),
            "evidence": read_rows(paths["evidence"]),
            "ready": True,
            "gaps": [],
            "conflicts": [],
            "failures": [],
            "documents": [],
        }
    write_json(root / "research.json", research)
    (root / "evaluation").mkdir(exist_ok=True)
    for s in EVAL_SPLITS:
        shutil.copyfile(paths[s], root / "evaluation" / (s + ".jsonl"))
    shutil.copyfile(paths["splits"], root / "source-splits.json")
    if "blueprint" in paths:
        shutil.copyfile(paths["blueprint"], root / "dataset-blueprint.json")
    write_json(root / "dataset-origin.json", value)
    return research


def checkout_version(value, directory):
    """Export a complete verified version to a fresh directory."""
    directory = Path(directory)
    if directory.exists():
        raise ValueError(f"导出目录已存在 {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp, checked_paths(value) as paths:
        staging = Path(tmp) / "files"
        staging.mkdir()
        for key, path in paths.items():
            target = staging / Path(value["paths"][key]).name
            if target.exists():
                raise ValueError(f"导出文件重名 {target.name}")
            shutil.copyfile(path, target)
        staging.rename(directory)
    return directory


def materialize_records(root, paths):
    for key in ("records", "dialogues"):
        shutil.copyfile(paths[key], root / (key + ".jsonl"))
    split_records(root)
    if "question_audit" in paths:
        shutil.copyfile(paths["question_audit"], root / "dataset-question-audit.json")
        return {"question_audit": "dataset-question-audit.json"}
    return {}


def imported_stage(task):
    cat = Catalog(task.registry)
    root, spec, stage = task.root, task.spec, task.stage
    value = cat.dataset(spec.role_id, spec.dataset_id)
    summary = {"数据集": value["name"], "dataset_id": value["id"], "split_counts": value["counts"]}
    if stage == "identify":
        role = cat.role(spec.role_id)
        identity = {
            "candidates": [
                {
                    "name": role["name"],
                    "world": role["world"],
                    "aliases": role["aliases"],
                    "description": "已审核角色数据集",
                }
            ],
            "selected": 0,
            "online": False,
        }
        write_json(root / "identity.json", identity)
        return StageResult(
            stage=stage, summary={**identity, **summary}, artifacts={"identity": "identity.json"}
        )
    if stage == "research":
        from .training import resolve_model

        materialize_protocol(root, value)
        base = resolve_model(root, spec)
        return StageResult(
            stage=stage,
            summary={**summary, "target_base": base["sha256"], "exposure": "回归题"},
            artifacts={
                "origin": "dataset-origin.json",
                "research": "research.json",
                "splits": "source-splits.json",
                "model": "model.json",
                **({"blueprint": "dataset-blueprint.json"} if "blueprint" in value["paths"] else {}),
                **{s: f"evaluation/{s}.jsonl" for s in EVAL_SPLITS},
            },
            quality_passed=True,
        )
    with checked_paths(value) as paths:
        dialogues = read_rows(paths["dialogues"])
        if stage == "pilot":
            samples = [r for r in dialogues if r["plan"]["split"] == "train"][: spec.pilot_count]
            write_rows(root / "pilot.jsonl", samples)
            return StageResult(
                stage=stage, summary={**summary, "accepted": len(samples)}, artifacts={"dialogues": "pilot.jsonl"}
            )
        audit = materialize_records(root, paths)
    return StageResult(
        stage=stage, summary=summary, artifacts={**{k: k + ".jsonl" for k in ("records", "dialogues", *SPLITS)}, **audit}
    )
