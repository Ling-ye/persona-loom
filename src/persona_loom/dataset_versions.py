"""Immutable role-owned dataset snapshots and sample-level editing."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field
from lf_tools.data import OverlapIndex
from persona_data.loom.release import isolation_keys
from persona_data.models import digest, now
from persona_data.loom.contracts import DialogueRecord
from persona_data.loom.store import read_rows, write_json, write_rows

from .catalog import load_json
from .dataset_storage import MANIFEST, open_files, publish_new
from .contracts import Strict
from .datasets import (
    EVAL_SPLITS,
    SPLITS,
    checked_paths,
    describe,
    export_sample,
    put_dataset,
    split_records,
    validate_slots,
)
from .question_overlap import lexical_duplicate


class EditBatch(Strict):
    edits: dict[str, list[str]] = Field(default_factory=dict)
    deletions: list[str] = Field(default_factory=list)


def public_version(data):
    created = data.get("created")
    if not created:
        from datetime import datetime, timezone

        path = Path(data["paths"]["dialogues"])
        if not path.is_file():
            path = path.parent / MANIFEST
        if path.is_file():
            created = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    return {
        **{k: data.get(k) for k in ("id", "role", "name", "counts", "approval", "parent", "changes")},
        "created": created,
        **({"dataset_status": data["dataset_status"]} if data.get("dataset_status") else {}),
    }


def load_content(paths):
    research = (
        load_json(paths["research"])
        if "research" in paths
        else {
            "character": load_json(paths["character"]),
            "evidence": read_rows(paths["evidence"]),
            "documents": [],
        }
    )
    rows = [DialogueRecord.model_validate(r) for r in read_rows(paths["dialogues"])]
    if "receipts" in paths:
        ledger = load_json(paths["receipts"])
    else:
        slots = load_json(paths["question_audit"])["slots"] if "question_audit" in paths else []
        audits = {s["record_id"]: s for s in slots if s.get("record_id")}
        if "reviews" in paths:
            audits.update({s["record_id"]: s for s in read_rows(paths["reviews"])})
        ledger = {
            "samples": {r.id: record_receipt(r, "ai", audit=audits.get(r.id)) for r in rows},
            "removed_openings": [],
        }
    return rows, research, ledger


def record_receipt(row, kind, **fields):
    return {"kind": kind, "digest": digest(row.model_dump(mode="json")), **fields}


def samples(catalog, role, ident, split="", offset=0, limit=25):
    if split not in ("", *SPLITS) or offset < 0 or not 1 <= limit <= 100:
        raise ValueError("样本分页或分区参数无效。")
    data = catalog.dataset(role, ident)
    keys = ("dialogues", "research", "character", "evidence", "receipts", "reviews", "question_audit")
    with open_files({k: data["paths"][k] for k in keys if k in data["paths"]}, data["hashes"]) as paths:
        rows, research, ledger = load_content(paths)
    evidence = {e["id"]: e for e in research["evidence"]}
    ordered = [r for r in rows if not split or r.plan.split == split]
    items = []
    for row in ordered[offset : offset + limit]:
        items.append(
            {
                "id": row.id,
                "split": row.plan.split,
                "messages": [m.model_dump() for m in row.messages],
                "targets": row.supervised_assistant_indices,
                "receipt": ledger["samples"][row.id],
                "reviews": [r.model_dump() for r in row.reviews],
                "evidence": [
                    {k: evidence[e].get(k) for k in ("id", "url", "quote", "speaker", "start", "end")}
                    for e in row.plan.evidence_ids
                ],
            }
        )
    events = {d["media_event"] for d in research.get("documents", [])
              if d.get("source_split") == "train" and d.get("media_event")
              and (d.get("media_review") or {}).get("cross_transcript")}
    return {"version": ident, "total": len(ordered), "offset": offset, "items": items,
            "clip_style_available": len(events) >= 2}


def freeze(catalog, role, parent, approval, rows, research, groups, cases, ledger, role_ids, changes):
    from .media_review import verify_media_partitions

    verify_media_partitions(research.get("documents", []), groups)
    root = catalog.store.home / "datasets"
    root.mkdir(exist_ok=True)
    key = digest([role, parent, approval])
    final = root / key
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "files"
        stage.mkdir()
        write_rows(stage / "dialogues.jsonl", rows)
        write_rows(
            stage / "records.jsonl",
            (item for row in rows for item in export_sample(row, ledger["samples"][row.id])),
        )
        split_records(stage)
        write_json(stage / "research.json", research)
        write_json(stage / "splits.json", groups)
        write_json(stage / "receipts.json", ledger)
        for split in EVAL_SPLITS:
            write_rows(stage / (split + ".jsonl"), cases[split])
        paths = {p.stem: p for p in stage.iterdir()}
        value = describe(role, "数据集 " + key[:8], paths, sorted(role_ids), approval)
        value.update(
            parent=parent,
            created=now(),
            changes=changes,
            paths={k: str(final / p.name) for k, p in paths.items()},
        )
        publish_new(final, paths, value, Path(tmp))
    return value


def revise(catalog, role, ident, batch):
    parent = catalog.dataset(role, ident)
    with checked_paths(parent) as paths:
        rows, research, ledger = load_content(paths)
        groups = load_json(paths["splits"])
        cases = {s: read_rows(paths[s]) for s in EVAL_SPLITS}
    deleted = set(batch.deletions)
    ids = {r.id for r in rows}
    if (
        set(batch.edits) & deleted
        or not (set(batch.edits) | deleted) <= ids
        or len(deleted) != len(batch.deletions)
    ):
        raise ValueError("修改清单中有重复或不属于此版本的样本。")
    result = []
    changes = {}
    removed = set(ledger["removed_openings"])
    for row in rows:
        if row.id in deleted:
            removed.add(row.messages[0].content)
            del ledger["samples"][row.id]
            continue
        if row.id in batch.edits:
            texts = batch.edits[row.id]
            if len(texts) != len(row.messages) or any(not t.strip() for t in texts):
                raise ValueError("请保留完整轮次，每条提问和回答都要有内容。")
            if texts != [m.content for m in row.messages]:
                prior = ledger["samples"][row.id]["digest"]
                if texts[0] != row.messages[0].content:
                    removed.add(row.messages[0].content)
                for message, text in zip(row.messages, texts):
                    message.content = text
                row.plan.opening = texts[0]
                row.reviews = []
                for annotation in row.annotations:
                    annotation.public_claims = []
                    annotation.lyric_text = None
                    annotation.lyric_song_id = None
                changes[row.id] = texts
                ledger["samples"][row.id] = record_receipt(
                    row, "human", source_version=ident, previous_digest=prior
                )
        result.append(row)
    if not changes and not deleted:
        return public_version(parent)
    approval = digest(["edit", ident, changes, sorted(deleted)])
    for version in catalog.datasets(role):
        if version.get("parent") == ident and version["approval"] == approval:
            return public_version(version)
    protected_cases = case_union(
        *cases.values(), ledger.get("protected_cases", []), role_cases(catalog, role)
    )
    ledger["protected_cases"] = protected_cases
    for record in result:
        if record.id not in changes:
            continue
        opening = record.messages[0].content
        if any(
            lexical_duplicate(opening, other.messages[0].content) for other in result if other.id != record.id
        ) or any(lexical_duplicate(opening, q) for c in protected_cases for q in c["users"]):
            raise ValueError("编辑后的题目与已有对话或冻结测评题重复。")
    ledger["removed_openings"] = sorted(removed)
    version = freeze(
        catalog,
        role,
        ident,
        approval,
        result,
        research,
        groups,
        cases,
        ledger,
        parent["character_ids"],
        {"edited": len(changes), "deleted": len(deleted), "status": "edited"},
    )
    with catalog.store.db() as db:
        put_dataset(db, version)
    return public_version(catalog.dataset(role, version["id"]))


def case_union(*sections):
    merged = {}
    for section in sections:
        for case in section:
            users = tuple(case["users"])
            item = merged.setdefault(
                users,
                {
                    "id": "protected-" + digest(users),
                    "users": list(users),
                    "group_id": "frozen:" + digest(users),
                    "evidence_ids": [],
                },
            )
            item["evidence_ids"] = sorted(set(item["evidence_ids"]) | set(case.get("evidence_ids", [])))
    return sorted(merged.values(), key=lambda case: case["id"])


def role_cases(catalog, role):
    from .eval_suites import Suites

    suites = Suites(catalog)
    entries = []
    for brief in suites.list(role):
        suite = suites.get(role, brief["id"])
        for split in suite["counts"]:
            entries.extend(suites.cases(suite, split))
    return entries


def parent_context(catalog, spec):
    frozen = role_cases(catalog, spec.role_id)
    if not spec.parent_dataset_id:
        return {"openings": [], "cases": case_union(frozen), "groups": {}}
    data = catalog.dataset(spec.role_id, spec.parent_dataset_id)
    with checked_paths(data) as paths:
        rows, research, ledger = load_content(paths)
        groups = load_json(paths["splits"])
        partitions = [read_rows(paths[s]) for s in EVAL_SPLITS]
    documents = version_documents(
        research.get("documents", []), Path(data["paths"].get("research", data["paths"]["dialogues"])).parent
    )
    return {
        "groups": groups,
        "documents": [{k: d.get(k) for k in ("url", "group", "text_sha256", "text_file", "media_event", "media_audio_sha256", "source_split") if k in d} for d in documents],
        "openings": [r.messages[0].content for r in rows] + ledger["removed_openings"],
        "cases": case_union(
            *partitions, ledger.get("protected_cases", []), frozen
        ),
    }


def version_documents(documents, origin):
    return [
        {**doc, "text_file": str((origin / doc["text_file"]).resolve())} if doc.get("text_file") else doc
        for doc in documents
    ]


def merged_version(catalog, row, approval):
    root = catalog.store.directory(row["id"])
    spec = row["spec"]
    parent = spec["parent_dataset_id"]
    role = spec["role_id"]
    incoming = [DialogueRecord.model_validate(r) for r in read_rows(root / "dialogues.jsonl")]
    reports = load_json(root / "dataset-question-audit.json")
    slots = {s["record_id"]: s for s in reports["slots"] if s["result"] == "accepted"}
    accepted_audit = {
        **reports,
        "slots": [slots[r.id] for r in incoming],
        "target": len(incoming),
        "accepted": len(incoming),
    }
    validate_slots(load_json(root / "dataset-blueprint.json"), accepted_audit, incoming)
    current = load_json(root / "research.json")
    groups = load_json(root / "source-splits.json")
    cases = {s: read_rows(root / "evaluation" / (s + ".jsonl")) for s in EVAL_SPLITS}
    frozen = [c for section in cases.values() for c in section]
    context_file = root / "parent-context.json"
    bound_cases = load_json(context_file)["cases"] if context_file.exists() else []
    current["documents"] = version_documents(current["documents"], root)
    conflicts = set()
    rows, ledger = [], {"samples": {}, "removed_openings": []}
    role_ids = {load_json(root / "corpus-ready.json")["character_id"]}
    if parent:
        base = catalog.dataset(role, parent)
        with checked_paths(base) as paths:
            rows, previous, ledger = load_content(paths)
            previous_groups = load_json(paths["splits"])
            historical = {s: read_rows(paths[s]) for s in EVAL_SPLITS}
        role_ids.update(base["character_ids"])
        for group, split in previous_groups.items():
            if groups.setdefault(group, split) != split:
                groups[group] = split
        # Preserve the parent's frozen assessment protocol for all its descendants.
        cases = historical
        evidence = {e["id"]: e for e in previous["evidence"]}
        for e in current["evidence"]:
            old = evidence.setdefault(e["id"], e)
            if old is not e and any(
                old.get(k) != e.get(k) for k in ("quote", "source_sha256", "split", "speaker", "status")
            ):
                conflicts.add(e["id"])
        documents = version_documents(
            previous.get("documents", []), Path(base["paths"].get("research", base["paths"]["dialogues"])).parent
        )
        current["documents"] = list(
            {(d["id"], d.get("text_sha256")): d for d in documents + current["documents"]}.values()
        )
        current["evidence"] = list(evidence.values())
    protected = [r.messages[0].content for r in rows] + ledger["removed_openings"]
    frozen = case_union(frozen, *cases.values(), bound_cases, ledger.get("protected_cases", []))
    ledger["protected_cases"] = frozen
    protected += [q for case in frozen for q in case["users"]]
    evidence = {e["id"]: e for e in current["evidence"]}
    index = OverlapIndex()
    for case in frozen:
        index.add(
            {
                "id": case["id"],
                "group_id": case["group_id"],
                "split": "test",
                "messages": [{"role": "user", "content": u} for u in case["users"]],
            }
        )
    partitions = dict(groups)
    for record in rows:
        partitions.update(dict.fromkeys(isolation_keys(record), record.plan.split))
        for item in export_sample(record, ledger["samples"][record.id]):
            index.add({**item, "id": item["sample_id"]})
    added = Counter()
    summary = row["results"]["dataset"]["result"]["summary"]
    rejected = list(summary.get("rejected_slots", []))
    for slot in reports["slots"]:
        reasons = [r for a in slot.get("dialogue_rejections", []) for r in a["reasons"]]
        reasons.extend(r for a in slot["screenings"] if not a["accepted"] for r in a.get("issues", []))
        if reasons:
            rejected.append({"slot": slot["slot"], "reasons": reasons})
    for record in incoming:
        if any(lexical_duplicate(record.messages[0].content, q) for q in protected):
            rejected.append({"id": record.id, "reason": "与已有、已删除或冻结测评题重复"})
            continue
        original = record.id
        record.id = row["id"] + ":" + original
        split = record.plan.split
        keys = isolation_keys(record)
        refs = record.plan.evidence_ids
        if any(
            ref in conflicts
            or ref not in evidence
            or evidence[ref]["split"] != split
            or evidence[ref]["status"] != "eligible"
            for ref in refs
        ):
            rejected.append({"id": original, "reason": "证据冲突、未经核实或来自其他分区"})
            continue
        if any(partitions.get(key, split) != split for key in keys):
            rejected.append({"id": original, "reason": "来源或派生样本跨分区"})
            continue
        exports = [{**item, "id": item["sample_id"]} for item in export_sample(record)]
        try:
            for item in exports:
                index.check(item)
        except ValueError as exc:
            rejected.append({"id": original, "reason": str(exc)})
            continue
        for item in exports:
            index.add(item)
        partitions.update(dict.fromkeys(keys, split))
        ledger["samples"][record.id] = record_receipt(
            record, "ai", source_run=row["id"], source_id=original, audit=slots[original]
        )
        rows.append(record)
        protected.append(record.messages[0].content)
        added[record.plan.split] += 1
    gaps = {s: max(0, spec[s + "_count"] - added[s]) for s in SPLITS}
    stats = {
        "added": {s: added[s] for s in SPLITS},
        "missing": gaps,
        "rejected": rejected,
        "stopped": row["results"]["dataset"]["result"]["summary"].get("stopped"),
        "status": "partial" if any(gaps.values()) else "complete",
    }
    write_json(root / "build-report.json", stats)
    if not sum(added.values()) or {r.plan.split for r in rows} != set(SPLITS):
        raise ValueError("没有可登记的新增数据或训练／验证分区不完整。详见构建报告。")
    return freeze(catalog, role, parent, approval, rows, current, groups, cases, ledger, role_ids, stats)
