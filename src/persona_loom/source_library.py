"""Role-owned source inputs and immutable links to the documents gathered by each run."""

import json
import re
from pathlib import Path, PureWindowsPath
from typing import Literal
from urllib.parse import unquote, urlsplit

from pydantic import Field

from persona_data.loom.store import file_hash
from persona_data.models import canonical, digest

from .catalog import load_json, packed
from .contracts import RunSpec, Strict, project_root
from .research import EXTENSIONS


class SourceInput(Strict):
    kind: Literal["url", "guidance", "file", "directory"]
    value: str = Field(min_length=1, max_length=8192)
    name: str = Field(default="", max_length=240)


def local_path(value):
    win = PureWindowsPath(value)
    if win.drive.startswith("\\\\"):
        host, _, distro = win.drive[2:].partition("\\")
        if host.lower() not in {"wsl$", "wsl.localhost"} or distro.lower() != "ubuntu-24.04":
            raise ValueError("请输入本机 WSL 路径或 Windows 盘符路径。")
        return Path("/", *win.parts[1:])
    if re.fullmatch(r"[A-Za-z]:", win.drive) and win.root:
        return Path("/mnt", win.drive[0].lower(), *win.parts[1:])
    return Path(value).expanduser()


def supported(path):
    return path.suffix.lower() in EXTENSIONS or path.name.endswith(".sources.json")


def normalized(kind, value):
    value = value.strip()
    if not value or any(c in value for c in "\r\n\0"):
        raise ValueError("每次请输入一条完整的来源。")
    if kind == "url":
        u = urlsplit(value)
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
            raise ValueError("请输入完整的 HTTP 或 HTTPS 网址。")
        return canonical(value)
    if kind in {"file", "directory"}:
        path = local_path(value)
        if kind == "file" and not supported(path):
            raise ValueError("支持 TXT、Markdown、PDF、资料 JSONL、SRT、VTT 和来源清单。")
        return str(path.resolve())
    return value


def legacy_kind(value):
    if value.startswith(("http://", "https://")):
        return "url"
    return "directory" if local_path(value).is_dir() else "file"


def location_key(value):
    if value.startswith(("https://", "http://")):
        return canonical(value)
    if value.startswith("file:"):
        return unquote(urlsplit(value).path)
    return value


def recorded_inputs(root, documents):
    """Recover the input path of older imports from their original capture receipts."""
    captures = {}
    result = {}
    for doc in documents:
        if doc.get("input_location") or doc.get("source_manifest_sha256"):
            continue
        folder = (root / doc.get("text_file", "")).resolve().parent
        if folder.parent != root / "sources":
            continue
        if folder not in captures:
            receipt = folder / "capture.json"
            captures[folder] = {}
            if receipt.is_file() and (folder / "original.raw").is_file():
                record = load_json(receipt)
                location = record.get("location")
                if (
                    location
                    and digest(location)[:24] == folder.name
                    and file_hash(folder / "original.raw") == record.get("raw_sha256")
                ):
                    captures[folder] = {(d["id"], d["text_sha256"]): location for d in record["documents"]}
        location = captures[folder].get((doc["id"], doc.get("text_sha256")))
        if location:
            result[doc["id"]] = location
    return result


class Sources:
    def __init__(self, catalog):
        self.catalog = catalog
        self.store = catalog.store
        with self.store.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS source_inputs(
                    id TEXT PRIMARY KEY, role TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
                    name TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1);
                CREATE INDEX IF NOT EXISTS source_role ON source_inputs(role);
                CREATE TABLE IF NOT EXISTS source_snapshots(
                    source TEXT, run TEXT, created TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(source,run));
                CREATE TABLE IF NOT EXISTS indexed_research(role TEXT, run TEXT, stamp TEXT, PRIMARY KEY(role,run));
            """)

    def register(self, role, kind, value, name="", *, legacy=False):
        self.catalog.role(role)
        value = value.strip() if legacy else normalized(kind, value)
        ident = digest([role, kind, value])
        name = name.strip() or (Path(value).name if kind in {"file", "directory"} else value)
        with self.store.db() as db:
            db.execute(
                "INSERT OR IGNORE INTO source_inputs(id,role,kind,value,name) VALUES(?,?,?,?,?)",
                (ident, role, kind, value, name),
            )
            if not legacy:
                db.execute("UPDATE source_inputs SET active=1,name=? WHERE id=?", (name, ident))
        return {"id": ident, "kind": kind, "value": value, "name": name}

    def inputs(self, role, ids):
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("请勾选本次要采集的数据源，每项只能选择一次。")
        self.catalog.role(role)
        with self.store.db() as db:
            rows = {
                r["id"]: dict(r)
                for r in db.execute(
                    "SELECT id,kind,value,name FROM source_inputs WHERE role=? AND active=1", (role,)
                )
            }
        if set(ids) - rows.keys():
            raise ValueError("所选来源不属于当前角色或已被替换。")
        return [rows[k] for k in ids]

    def replace(self, role, ident, entry):
        self.inputs(role, [ident])
        value = self.register(role, entry.kind, entry.value, entry.name)
        if value["id"] != ident:
            with self.store.db() as db:
                db.execute("UPDATE source_inputs SET active=0 WHERE role=? AND id=?", (role, ident))
        return value

    def sync(self, role):
        profile = self.catalog.role(role)
        for value in self.catalog.reference_sources(role):
            self.register(role, legacy_kind(value), value, legacy=True)
        if profile.get("source_registry"):
            source = self.register(
                role, "pack", profile["source_registry"], "第 8 章已审核角色资料包", legacy=True
            )
            self.index_pack(profile, source)
        for brief in self.catalog.runs(role):
            path = self.store.directory(brief["id"]) / "research.json"
            if not path.is_file():
                continue
            with self.store.db() as db:
                if db.execute(
                    "SELECT 1 FROM indexed_research WHERE role=? AND run=? AND stamp=?",
                    (role, brief["id"], "inputs-v2:" + str(path.stat().st_mtime_ns)),
                ).fetchone():
                    continue
            row = self.store.get(brief["id"])
            root = self.store.artifact_directory(row, "research")
            path = root / "research.json"
            if not path.is_file() or row["spec"].get("dataset_id") or row["spec"].get("evaluation_version"):
                continue
            stamp = "inputs-v2:" + str(path.stat().st_mtime_ns)
            with self.store.db() as db:
                if db.execute(
                    "SELECT 1 FROM indexed_research WHERE role=? AND run=? AND stamp=?",
                    (role, root.name, stamp),
                ).fetchone():
                    continue
            result = row["results"].get("research")
            if not result:
                continue
            from .contracts import StageResult

            if (
                self.store.fingerprint(brief["id"], StageResult.model_validate(result["result"]))
                != result["fingerprint"]
            ):
                continue
            report = load_json(path)
            spec = row["spec"]
            entries = spec.get("source_entries") or [
                self.register(role, legacy_kind(v), v, legacy=True) for v in spec.get("sources", [])
            ]
            if spec.get("use_role_pack") and profile.get("source_registry"):
                entries = [
                    self.register(
                        role, "pack", profile["source_registry"], "第 8 章已审核角色资料包", legacy=True
                    )
                ]
            if not spec.get("source_entries") and report.get("discoveries"):
                entries.append(self.register(role, "guidance", "历史角色检索", legacy=True))
            origins = recorded_inputs(root, report.get("documents", []) + report.get("duplicates", []))
            self.index(
                role,
                root.name,
                row["created"],
                entries,
                report,
                stamp,
                report_hash=file_hash(path),
                origins=origins,
            )

    def index_pack(self, profile, source):
        from tempfile import TemporaryDirectory

        from .roles import collect_pack

        pointer = project_root() / profile["source_registry"]
        if not pointer.is_file():
            return
        revision = "pack-" + file_hash(pointer)
        with self.store.db() as db:
            previous = db.execute(
                "SELECT payload FROM source_snapshots WHERE source=? AND run=?", (source["id"], revision)
            ).fetchone()
            if previous and not json.loads(previous[0]).get("failures"):
                return
        parent = self.store.home / "source-packs"
        parent.mkdir(exist_ok=True)
        dest = parent / revision
        try:
            if not dest.exists():
                with TemporaryDirectory(dir=parent) as tmp:
                    staging = Path(tmp) / "snapshot"
                    staging.mkdir()
                    collect_pack(
                        staging,
                        RunSpec(
                            kind="dataset",
                            character=profile["name"],
                            role_id=profile["id"],
                            use_role_pack=True,
                            canon_cutoff=profile["canon_cutoff"],
                        ),
                    )
                    try:
                        staging.rename(dest)
                    except OSError:
                        if not dest.is_dir():
                            raise
            report = load_json(dest / "research.json")
        except (ValueError, OSError) as exc:
            report = {
                "failures": [{"source_id": source["id"], "location": source["value"], "reason": str(exc)}]
            }
        self.index(
            profile["id"],
            revision,
            load_json(pointer).get("updated_at", ""),
            [source],
            report,
            revision,
            report_hash=file_hash(dest / "research.json") if (dest / "research.json").is_file() else None,
        )

    def index(self, role, run, created, entries, report, stamp, *, report_hash=None, origins=None):
        documents = report.get("documents", []) + report.get("duplicates", [])
        origins = origins or {}
        with self.store.db() as db:
            for entry in entries:
                kind, value, ident = entry["kind"], entry["value"], entry["id"]
                key = location_key(value)
                discoveries = [
                    d
                    for d in report.get("discoveries", [])
                    if ident in d.get("source_ids", [])
                    or (kind == "guidance" and not d.get("source_ids") and value == "历史角色检索")
                ]
                links = {location_key(u) for d in discoveries for u in d["urls"]}
                manifest = Path(value) if value.endswith(".sources.json") else None
                manifest_hash = file_hash(manifest) if manifest and manifest.is_file() else None

                def match(loc):
                    loc = location_key(loc)
                    return (
                        loc == key or loc in links or (kind == "directory" and Path(loc).is_relative_to(key))
                    )

                docs = [
                    d["id"]
                    for d in documents
                    if kind == "pack"
                    or ident in d.get("source_ids_input", [])
                    or match(d.get("input_location", d.get("url", "")))
                    or (d["id"] in origins and match(origins[d["id"]]))
                    or (manifest_hash and d.get("source_manifest_sha256") == manifest_hash)
                ]
                failures = [
                    f
                    for f in report.get("failures", [])
                    if match(f.get("location", "")) or f.get("source_id") == ident
                ]
                pending = [loc for loc in report.get("deferred", []) if match(loc)]
                selected = set(docs)
                versions = {d.get("evidence_version") for d in documents if d["id"] in selected} - {None}
                count = sum(
                    e["document_id"] in selected or e.get("version_id") in versions
                    for e in report.get("evidence", [])
                )
                snapshot = {
                    "documents": docs,
                    "evidence_count": count,
                    "failures": failures,
                    "links": sorted(links),
                    "report_hash": report_hash,
                    "deferred": pending,
                    "searches": discoveries,
                    "input_locations": {doc_id: origins[doc_id] for doc_id in docs if doc_id in origins},
                }
                db.execute(
                    "INSERT OR REPLACE INTO source_snapshots VALUES(?,?,?,?)",
                    (ident, run, created, packed(snapshot)),
                )
            db.execute("INSERT OR REPLACE INTO indexed_research VALUES(?,?,?)", (role, run, stamp))

    def list(self, role):
        self.sync(role)
        with self.store.db() as db:
            values = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM source_inputs WHERE role=? AND active=1 ORDER BY rowid", (role,)
                )
            ]
            for v in values:
                snap = db.execute(
                    "SELECT run,payload FROM source_snapshots WHERE source=? ORDER BY created DESC,run DESC LIMIT 1",
                    (v["id"],),
                ).fetchone()
                snapshot = json.loads(snap["payload"]) if snap else {}
                v.update(
                    snapshot=snap["run"] if snap else None,
                    documents=len(snapshot.get("documents", [])),
                    evidence=snapshot.get("evidence_count", 0),
                    errors=len(snapshot.get("failures", [])),
                )
                v["status"] = (
                    "待采集"
                    if not snap
                    else "部分失败"
                    if v["documents"] and v["errors"]
                    else "采集失败"
                    if v["errors"]
                    else "已采集"
                    if v["documents"]
                    else "无可用原文"
                )
        return values

    def detail(self, role, ident, snapshot=None, document=None):
        self.sync(role)
        with self.store.db() as db:
            row = db.execute("SELECT * FROM source_inputs WHERE role=? AND id=?", (role, ident)).fetchone()
            if not row:
                raise ValueError("当前角色没有这条来源。")
            snaps = db.execute(
                "SELECT run,created,payload FROM source_snapshots WHERE source=? ORDER BY created DESC,run DESC",
                (ident,),
            ).fetchall()
        view = {
            **dict(row),
            "snapshots": [{"id": s["run"], "created": s["created"]} for s in snaps],
            "documents": [],
        }
        if not snaps and not snapshot:
            return view
        found = next((s for s in snaps if not snapshot or s["run"] == snapshot), None)
        if not found:
            raise ValueError("来源快照不存在。")
        origin = (
            self.store.home / "source-packs" / found["run"]
            if found["run"].startswith("pack-")
            else self.store.directory(found["run"])
        )
        info = json.loads(found["payload"])
        path = origin / "research.json"
        if info.get("report_hash") and (not path.is_file() or file_hash(path) != info["report_hash"]):
            raise ValueError("原文采集快照缺失或指纹已改变。")
        report = load_json(path) if path.is_file() else {}
        ids = set(info.pop("documents"))
        origins = info.pop("input_locations", {})
        docs = [d for d in report.get("documents", []) + report.get("duplicates", []) if d["id"] in ids]
        docs = [{**d, "input_location": origins[d["id"]]} if d["id"] in origins else d for d in docs]
        view.update(
            info,
            snapshot=found["run"],
            documents=[
                {
                    k: d[k]
                    for k in ("id", "url", "title", "input_location", "text_sha256", "duplicate_of_group")
                    if k in d
                }
                for d in docs
            ],
        )
        if document:
            doc = next((d for d in docs if d["id"] == document), None)
            if not doc:
                raise ValueError("文档不属于该快照。")
            path = (origin / doc["text_file"]).resolve()
            if not path.is_relative_to(origin) or not path.is_file() or file_hash(path) != doc["text_sha256"]:
                raise ValueError("原文缺失或内容已改变。")
            view.update(
                text=path.read_text(encoding="utf-8"),
                citations=[
                    e
                    for e in report.get("evidence", [])
                    if e["document_id"] == document
                    or doc.get("evidence_version")
                    and e.get("version_id") == doc["evidence_version"]
                ],
            )
        return view
