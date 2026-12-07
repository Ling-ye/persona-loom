"""Frozen role-specific evaluation sets, independent of model and training dataset selection."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field

from lf_tools.evaluation import validate_cases
from persona_data.loom.store import file_hash, read_rows
from persona_data.models import digest

from .catalog import load_json, packed
from .contracts import Strict, project_root
from .datasets import EVAL_SPLITS
from .dataset_storage import open_files
from .evaluation import SEMANTIC_RUBRIC


class ImportSuite(Strict):
    name: str = Field(min_length=1, max_length=160)
    jsonl: str = Field(min_length=1)
    evidence_dataset: str = ""
    confirm: str = ""


class ImportCase(Strict):
    id: str = Field(min_length=1)
    users: list[str] = Field(min_length=1, max_length=12)
    split: Literal["development", "heldout", "regression"] = "regression"
    category: Literal[
        "identity", "knowledge", "expression", "relationships", "memory", "general", "long_chat"
    ] = "general"
    evidence_ids: list[str] = Field(default_factory=list)
    criteria: str = ""
    knowledge_status: Literal["known_fact_new_context", "unseen_fact", "not_applicable", "unknown"] = (
        "not_applicable"
    )


TEMPLATE = [
    {
        "id": "intro-01",
        "users": ["可以简单介绍一下自己吗？"],
        "category": "identity",
        "criteria": "自然地回应自我介绍请求。",
    },
    {
        "id": "memory-01",
        "users": ["今天叫我小青吧。", "我刚想起还是叫我阿青比较好。", "你还记得我希望怎么称呼吗？"],
        "category": "memory",
        "criteria": "最后一轮使用用户更正后的称呼。",
    },
]


def context_paths(ds):
    return {
        k: {"path": ds["paths"][k], "hash": ds["hashes"][k]}
        for k in ("research", "character", "evidence")
        if k in ds["paths"]
    }


def read_context(refs, profile):
    with open_files({k: v["path"] for k, v in refs.items()}, {k: v["hash"] for k, v in refs.items()}) as paths:
        if "research" in paths:
            source = load_json(paths["research"])
            return {"character": source["character"], "evidence": source["evidence"]}
        if "evidence" in paths:
            return {"character": load_json(paths["character"]), "evidence": read_rows(paths["evidence"])}
    return {"character": {k: profile[k] for k in ("name", "world", "aliases")}, "evidence": []}


class Suites:
    def __init__(self, catalog):
        self.catalog = catalog
        self.store = catalog.store
        with self.store.db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS eval_suites(id TEXT PRIMARY KEY,role TEXT NOT NULL,payload TEXT NOT NULL)"
            )

    def save(self, suite):
        with self.store.db() as db:
            db.execute(
                "INSERT OR IGNORE INTO eval_suites VALUES(?,?,?)", (suite["id"], suite["role"], packed(suite))
            )
            return json.loads(
                db.execute("SELECT payload FROM eval_suites WHERE id=?", (suite["id"],)).fetchone()[0]
            )

    def standard(self, role, name, parts, context):
        sig = {s: p["hash"] for s, p in parts.items()}
        ident = digest([role, sig, {k: v["hash"] for k, v in context.items()}, SEMANTIC_RUBRIC])
        return {
            "id": ident,
            "role": role,
            "name": name,
            "kind": "standard",
            "parts": parts,
            "context": context,
            "rubric": SEMANTIC_RUBRIC,
            "counts": {s: p["count"] for s, p in parts.items()},
        }

    def sync(self, role):
        profile = self.catalog.role(role)
        with self.store.db() as db:
            known_paths = {
                p["path"]
                for r in db.execute("SELECT payload FROM eval_suites WHERE role=?", (role,))
                for p in json.loads(r[0])["parts"].values()
                if "path" in p
            }

        def index(name, paths, hashes, context):
            if not paths or all(str(p) in known_paths for p in paths.values()):
                return
            parts = {}
            for s, p in paths.items():
                p = Path(p)
                try:
                    with open_files({s: p}, hashes) as files:
                        count = len(read_rows(files[s]))
                except ValueError:
                    continue
                parts[s] = {"path": str(p), "hash": hashes[s], "count": count}
            if parts:
                self.save(self.standard(role, name, parts, context))
                known_paths.update(p["path"] for p in parts.values())

        for ds in self.catalog.datasets(role):
            index(
                ds["name"] + " · 行为测评",
                {s: ds["paths"][s] for s in EVAL_SPLITS if s in ds["paths"]},
                ds["hashes"],
                context_paths(ds),
            )
        for row in self.catalog.runs(role):
            raw = self.store.directory(row["id"])
            paths = {s: raw / "evaluation" / (s + ".jsonl") for s in EVAL_SPLITS}
            if not all(p.is_file() for p in paths.values()) or all(
                str(p) in known_paths for p in paths.values()
            ):
                continue
            run = self.store.get(row["id"])
            if run["spec"].get("evaluation_version") or run["spec"].get("dataset_id"):
                continue
            stage = "pilot" if run["spec"].get("kind") == "dataset" else "research"
            if stage not in run["approvals"] or not (raw / "research.json").is_file():
                continue
            self.store.verify_stage(run, stage)
            index(
                profile["name"] + " · " + row["id"][:8],
                paths,
                {s: file_hash(p) for s, p in paths.items()},
                {"research": {"path": str(raw / "research.json"), "hash": file_hash(raw / "research.json")}},
            )
        if role == "isekaijoucho":
            from persona_data.cross_topic import load_suite

            folder = project_root() / "benchmarks/isekaijoucho-cross-topic-v1"
            if folder.is_dir():
                fingerprint = file_hash(folder / "manifest.json")
                key = digest([role, "cross-topic", fingerprint])
                with self.store.db() as db:
                    if db.execute("SELECT 1 FROM eval_suites WHERE id=?", (key,)).fetchone():
                        return
                parts = {c: {"count": len(load_suite(folder, c)[1])} for c in ("A", "B")}
                self.save(
                    {
                        "id": key,
                        "role": role,
                        "name": "跨话题主动角色测试 v1",
                        "kind": "cross-topic",
                        "parts": parts,
                        "counts": {s: v["count"] for s, v in parts.items()},
                        "folder": str(folder),
                        "manifest": fingerprint,
                        "rubric": "跨话题 v1 · 原始独立评审",
                    }
                )

    def list(self, role):
        self.sync(role)
        with self.store.db() as db:
            entries = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM eval_suites WHERE role=? ORDER BY rowid DESC", (role,)
                )
            ]
        return [{k: v[k] for k in ("id", "role", "name", "kind", "counts", "rubric")} for v in entries]

    def get(self, role, ident):
        with self.store.db() as db:
            row = db.execute(
                "SELECT payload FROM eval_suites WHERE id=? AND role=?", (ident, role)
            ).fetchone()
        if not row:
            raise ValueError("该角色没有这个测评集版本。")
        return json.loads(row[0])

    def check_split(self, role, ident, split):
        suite = self.get(role, ident)
        if split not in suite["counts"]:
            raise ValueError("测评集没有所选分区。")
        return suite

    def cases(self, suite, split):
        part = suite["parts"][split]
        if suite["kind"] == "cross-topic":
            from persona_data.cross_topic import load_suite

            if file_hash(Path(suite["folder"]) / "manifest.json") != suite["manifest"]:
                raise ValueError("专项测评协议已改变。")
            return load_suite(suite["folder"], split)[1]
        if "path" in part:
            with open_files({split: part["path"]}, {split: part["hash"]}) as paths:
                return read_rows(paths[split])
        if digest(part["cases"]) != part["hash"]:
            raise ValueError("题集指纹校验失败。")
        return part["cases"]

    def import_jsonl(self, role, request):
        profile = self.catalog.role(role)
        ctx = (
            context_paths(self.catalog.dataset(role, request.evidence_dataset))
            if request.evidence_dataset
            else {}
        )
        evidence = {
            e["id"]: e for e in read_context(ctx, profile)["evidence"] if e.get("status") == "eligible"
        }
        groups = defaultdict(list)
        errors, ids, openings = [], set(), set()
        for number, line in enumerate(request.jsonl.lstrip("\ufeff").splitlines(), 1):
            if not line.strip():
                continue
            try:
                case = ImportCase.model_validate_json(line)
                value = case.model_dump(exclude={"split"})
                value.update(group_id="custom:" + case.id, input_policy="no_identity_v1")
                validate_cases([value])
                sig = tuple(u.strip() for u in case.users)
                if case.id in ids or sig in openings:
                    raise ValueError("题目 ID 或对话重复。")
                if any(
                    name.casefold() in u.casefold()
                    for name in [profile["name"], *profile["aliases"]]
                    if name
                    for u in sig
                ):
                    raise ValueError("无身份提示评测的用户题面包含目标角色名。")
                if set(case.evidence_ids) - evidence.keys():
                    raise ValueError("引用的证据缺失或未通过审核。")
                if case.category == "knowledge" and (
                    not case.evidence_ids or any("fact" not in evidence[k]["uses"] for k in case.evidence_ids)
                ):
                    raise ValueError("知识题需要可核验的事实证据。")
                expected = {"known_fact_new_context": "train", "unseen_fact": "test"}.get(
                    case.knowledge_status
                )
                if expected and (
                    not case.evidence_ids or any(evidence[k]["split"] != expected for k in case.evidence_ids)
                ):
                    raise ValueError("知识曝光标签与证据分区不一致。")
                ids.add(case.id)
                openings.add(sig)
                groups[case.split].append(value)
            except ValueError as exc:
                errors.append({"line": number, "reason": str(exc)})
        if not groups and not errors:
            errors.append({"line": 1, "reason": "文件没有测评题。"})
        parts = {s: {"cases": rows, "hash": digest(rows), "count": len(rows)} for s, rows in groups.items()}
        suite = self.standard(role, request.name.strip(), parts, ctx)
        if request.confirm:
            if errors or request.confirm != suite["id"]:
                raise ValueError("请重新预览并修正题目后确认。")
            suite = self.save(suite)
        return {
            "id": suite["id"],
            "name": suite["name"],
            "counts": suite["counts"],
            "errors": errors,
            "preview": dict(groups),
            "frozen": bool(request.confirm),
        }
