"""Additive SQLite index. Run checkpoints and approval fingerprints are owned by RunStore."""

import json
import unicodedata
from pathlib import Path

from persona_data.loom.store import file_hash
from persona_data.models import digest, now

from .contracts import normalize_reference_sources, project_root


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def normalized(text):
    return unicodedata.normalize("NFKC", text.strip()).casefold()


def adapter_files(path):
    root = Path(path)
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        if (root / name).is_file():
            files[name] = file_hash(root / name)
    if "adapter_config.json" not in files or len(files) < 2:
        raise ValueError(f"LoRA 文件不完整 {root}")
    return files


class Catalog:
    def __init__(self, store):
        self.store = store
        with store.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS role_views (role TEXT, field TEXT, value TEXT NOT NULL, PRIMARY KEY(role,field));
                CREATE TABLE IF NOT EXISTS chats (role TEXT, version TEXT, messages TEXT NOT NULL, PRIMARY KEY(role,version));
                CREATE TABLE IF NOT EXISTS roles (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS role_reference_sources (
                    role TEXT NOT NULL REFERENCES roles(id), source TEXT NOT NULL, PRIMARY KEY(role,source));
                CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, role TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dataset_status (
                    role TEXT NOT NULL, dataset TEXT PRIMARY KEY REFERENCES datasets(id),
                    status TEXT NOT NULL CHECK(status IN ('official','archived')));
                CREATE UNIQUE INDEX IF NOT EXISTS one_official_dataset
                    ON dataset_status(role) WHERE status='official';
                CREATE TABLE IF NOT EXISTS versions (id TEXT PRIMARY KEY, role TEXT NOT NULL, base TEXT NOT NULL,
                    payload TEXT NOT NULL, created TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS version_scope ON versions(role,base);
                CREATE TABLE IF NOT EXISTS archived_versions (
                    id TEXT PRIMARY KEY, role TEXT NOT NULL, base TEXT NOT NULL, payload TEXT NOT NULL,
                    created TEXT NOT NULL, archived_at TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS keep_versions_archived BEFORE INSERT ON versions
                    WHEN EXISTS (SELECT 1 FROM archived_versions WHERE id=NEW.id)
                    BEGIN SELECT RAISE(IGNORE); END;
                CREATE TABLE IF NOT EXISTS branches (role TEXT, base TEXT, name TEXT, head TEXT NOT NULL,
                    PRIMARY KEY(role,base,name));
                CREATE TABLE IF NOT EXISTS favorites (role TEXT, base TEXT, version TEXT NOT NULL, PRIMARY KEY(role,base));
                CREATE TABLE IF NOT EXISTS assessments (id TEXT PRIMARY KEY, role TEXT NOT NULL, version TEXT NOT NULL,
                    payload TEXT NOT NULL, created TEXT NOT NULL);
            """)
            for p in load_json(project_root() / "presets/roles.json"):
                db.execute(
                    "INSERT INTO roles VALUES(?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload "
                    "WHERE roles.payload<>excluded.payload",
                    (p["id"], packed(p)),
                )

    def roles(self):
        with self.store.db() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT payload FROM roles ORDER BY rowid")]

    def resolve_role(self, name, world="", *, role_id="", create=False, references=()):
        sources = normalize_reference_sources(references)
        roles = self.roles()
        matches = []
        for role in roles:
            if role_id and role["id"] != role_id:
                continue
            if normalized(name) not in {normalized(v) for v in [role["name"], *role["aliases"]]}:
                continue
            if world and normalized(world) not in {
                normalized(v) for v in [role["world"], *role.get("world_aliases", [])]
            }:
                continue
            matches.append(role)
        if len(matches) == 1:
            role = matches[0]
            if not create or not sources:
                return role
        else:
            if matches or role_id or not create:
                raise ValueError("请按角色 ID 和作品选择唯一角色。")
            name, world = name.strip(), world.strip()
            if not name:
                raise ValueError("请输入角色名。")
            rid = digest([normalized(name), normalized(world)])[:20]
            role = {"id": rid, "name": name, "world": world, "aliases": []}
        with self.store.db() as db:
            db.execute("INSERT OR IGNORE INTO roles VALUES(?,?)", (role["id"], packed(role)))
            db.executemany("INSERT OR IGNORE INTO role_reference_sources VALUES(?,?)",
                           ((role["id"], source) for source in sources))
        return role

    def reference_sources(self, rid):
        with self.store.db() as db:
            return [row[0] for row in db.execute(
                "SELECT source FROM role_reference_sources WHERE role=? ORDER BY rowid", (rid,),
            )]

    def role(self, rid):
        for p in self.roles():
            if p["id"] == rid:
                return p
        raise ValueError("未知角色 ID。")

    def role_for_spec(self, spec):
        if spec.get("role_id"):
            return self.role(spec["role_id"])["id"]
        return self.resolve_role(
            spec["character"], spec.get("world", ""), role_id=spec.get("role_id", ""), create=True
        )["id"]

    def runs(self, rid):
        self.role(rid)
        with self.store.db() as db:
            rows = db.execute(
                "SELECT id,spec,stage,status,created FROM runs ORDER BY created DESC"
            ).fetchall()
        return [
            {k: row[k] for k in ("id", "stage", "status", "created")}
            for row in rows
            if ((spec := json.loads(row["spec"])).get("role_id") or self.role_for_spec(spec)) == rid
        ]

    def check_run(self, rid, run_id):
        row = self.store.get(run_id)
        if self.role_for_spec(row["spec"]) != rid:
            raise ValueError("任务属于其他角色。")
        return row

    def datasets(self, rid, *, include_archived=False):
        with self.store.db() as db:
            rows = db.execute(
                """SELECT d.payload,s.status FROM datasets d
                   LEFT JOIN dataset_status s ON s.dataset=d.id AND s.role=d.role
                   WHERE d.role=? AND (? OR s.status IS NOT 'archived')
                   ORDER BY (s.status IS 'official') DESC,d.rowid DESC""",
                (rid, include_archived),
            )
            return [dict(json.loads(payload), dataset_status=status) if status else json.loads(payload)
                    for payload, status in rows]

    def official_dataset(self, rid):
        with self.store.db() as db:
            row = db.execute(
                "SELECT dataset FROM dataset_status WHERE role=? AND status='official'", (rid,)
            ).fetchone()
        return row[0] if row else ""

    def training_dataset(self, rid, requested):
        official = self.official_dataset(rid)
        if official and requested and official != requested:
            raise ValueError("该角色仅允许使用当前正式训练集。历史数据集和候选版本可供查阅。")
        return official or requested

    def set_official_dataset(self, rid, ident, *, snapshot=None, expected_parent=None):
        """Pin a reviewed version without changing historical payloads or model references."""
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if expected_parent is not None:
                row = db.execute(
                    "SELECT dataset FROM dataset_status WHERE role=? AND status='official'", (rid,)
                ).fetchone()
                if not row or row[0] != expected_parent:
                    raise ValueError("正式版本已经变化，请重新核验升级起点")
            if snapshot is not None:
                if (snapshot["role"], snapshot["id"]) != (rid, ident):
                    raise ValueError("正式版本与待登记的数据集不匹配。")
                from .datasets import put_dataset
                put_dataset(db, snapshot)
            if not db.execute("SELECT 1 FROM datasets WHERE role=? AND id=?", (rid, ident)).fetchone():
                raise ValueError("该版本不属于此角色。")
            if db.execute("SELECT 1 FROM dataset_status WHERE role=? AND dataset=? AND status='official'",
                          (rid, ident)).fetchone():
                return
            db.execute(
                """INSERT OR REPLACE INTO dataset_status(role,dataset,status)
                   SELECT role,id,'archived' FROM datasets WHERE role=? AND id<>?""", (rid, ident)
            )
            db.execute("INSERT OR REPLACE INTO dataset_status VALUES(?,?,'official')", (rid, ident))
            db.execute("INSERT OR REPLACE INTO role_views VALUES(?,'dataset',?)", (rid, ident))

    def dataset(self, rid, ident):
        with self.store.db() as db:
            row = db.execute("SELECT payload FROM datasets WHERE role=? AND id=?", (rid, ident)).fetchone()
        if not row:
            raise ValueError("该角色没有此已审核数据集。")
        return json.loads(row[0])

    def versions(self, rid, base="", *, include_archived=False):
        with self.store.db() as db:
            rows = db.execute(
                "SELECT payload FROM (SELECT id,role,base,payload,created FROM versions "
                "UNION ALL SELECT id,role,base,payload,created FROM archived_versions WHERE ?) "
                "WHERE role=? AND (?='' OR base=?) ORDER BY created DESC,id",
                (include_archived, rid, base, base),
            )
            return [json.loads(r[0]) for r in rows]

    def archive_versions(self, rid, base, versions):
        """Remove model versions from the active catalog while keeping their lineage and assets."""
        ids = set(versions)
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            scoped = {row[0] for row in db.execute(
                "SELECT id FROM versions WHERE role=? AND base=? UNION ALL "
                "SELECT id FROM archived_versions WHERE role=? AND base=?",
                (rid, base, rid, base),
            )}
            if ids - scoped:
                raise ValueError("归档的模型版本必须属于指定角色和底座。")
            archived_at = now()
            db.executemany(
                "INSERT INTO archived_versions "
                "SELECT id,role,base,payload,created,? FROM versions WHERE id=?",
                ((archived_at, ident) for ident in ids),
            )
            db.executemany("DELETE FROM versions WHERE id=?", ((ident,) for ident in ids))
            db.execute(
                "DELETE FROM role_views WHERE role=? AND field='version' "
                "AND value IN (SELECT id FROM archived_versions)",
                (rid,),
            )

    @staticmethod
    def has_model_files(version):
        adapter = Path(version["adapter"])
        base = Path(version["base"]["path"])
        return (
            not version.get("missing")
            and bool(version.get("files"))
            and all((adapter / name).is_file() for name in version["files"])
            and (base / "config.json").is_file()
            and all((base / name).is_file() for name in version["base"].get("files", {}))
        )

    def version(self, rid, ident, *, verify=False):
        with self.store.db() as db:
            row = db.execute(
                "SELECT payload FROM versions WHERE role=? AND id=? UNION ALL "
                "SELECT payload FROM archived_versions WHERE role=? AND id=?",
                (rid, ident, rid, ident),
            ).fetchone()
        if not row:
            raise ValueError("该角色没有此模型版本。")
        v = json.loads(row[0])
        if verify:
            if v.get("missing") or not v.get("files") or adapter_files(v["adapter"]) != v["files"]:
                raise ValueError("所选 LoRA 缺失或指纹发生变化。")
            if not Path(v["base"]["path"]).joinpath("config.json").exists():
                raise ValueError("所选版本的底座缺失。")
        return v

    def branches(self, rid, base):
        with self.store.db() as db:
            return {
                r[0]: r[1]
                for r in db.execute("SELECT name,head FROM branches WHERE role=? AND base=?", (rid, base))
            }

    def preference(self, rid, base):
        with self.store.db() as db:
            r = db.execute(
                "SELECT version FROM favorites WHERE role=? AND base=? "
                "AND NOT EXISTS (SELECT 1 FROM archived_versions WHERE id=favorites.version)",
                (rid, base),
            ).fetchone()
            return r[0] if r else None

    def favorite(self, rid, ident):
        v = self.version(rid, ident, verify=True)
        with self.store.db() as db:
            db.execute("INSERT OR REPLACE INTO favorites VALUES(?,?,?)", (rid, v["base"]["sha256"], ident))
        return ident

    def fork(self, rid, ident, name):
        import re

        if not re.fullmatch(r"[\w.-]{1,80}", name):
            raise ValueError("分支名仅支持文字、数字、点、横线或下划线。")
        v = self.version(rid, ident, verify=True)
        with self.store.db() as db:
            count = db.execute(
                "INSERT OR IGNORE INTO branches VALUES(?,?,?,?)", (rid, v["base"]["sha256"], name, ident)
            ).rowcount
            if not count:
                raise ValueError("分支名已存在。")
        return name

    def remember(self, rid, field, value):
        if field not in {"base", "branch", "version", "run", "page", "dataset", "suite", "source_ids", "excluded_sources"}:
            raise ValueError("未知工作台字段。")
        if field == "page" and value not in {"dataset", "training", "evaluation"}:
            raise ValueError("未知角色页面。")
        if value and field == "dataset":
            self.dataset(rid, value)
        if value and field == "version":
            self.version(rid, value)
        if value and field == "run":
            self.check_run(rid, value)
        if field in {"source_ids", "excluded_sources"}:
            value = packed(value)
        with self.store.db() as db:
            db.execute("INSERT OR REPLACE INTO role_views VALUES(?,?,?)", (rid, field, value or ""))

    def view(self, rid):
        with self.store.db() as db:
            return {key: (json.loads(value) if key in {"source_ids", "excluded_sources"} else value)
                    for key, value in db.execute("SELECT field,value FROM role_views WHERE role=?", (rid,))}

    def conversation(self, rid, version):
        self.version(rid, version)
        with self.store.db() as db:
            row = db.execute(
                "SELECT messages FROM chats WHERE role=? AND version=?", (rid, version)
            ).fetchone()
            return json.loads(row[0]) if row else []

    def save_chat(self, rid, version, old, messages):
        self.version(rid, version)
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.conversation(rid, version) != old:
                raise ValueError("会话已在另一个页面更新，请刷新。")
            db.execute("INSERT OR REPLACE INTO chats VALUES(?,?,?)", (rid, version, packed(messages)))

    def assessments(self, rid, version):
        self.version(rid, version)
        with self.store.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM assessments WHERE role=? AND version=? ORDER BY created DESC",
                    (rid, version),
                )
            ]


def put_version(db, value):
    found = db.execute("SELECT payload FROM versions WHERE id=?", (value["id"],)).fetchone()
    stored = found or db.execute("SELECT payload FROM archived_versions WHERE id=?", (value["id"],)).fetchone()
    if stored:
        existing = json.loads(stored[0])
        if (existing["role"], existing["base"]["sha256"], existing["files"]) != (
            value["role"],
            value["base"]["sha256"],
            value["files"],
        ):
            raise ValueError("模型版本 ID 已绑定其他角色、底座或 LoRA 指纹。")
        if found and existing["missing"] != value["missing"]:
            existing.update(missing=value["missing"], status=value["status"])
            db.execute("UPDATE versions SET payload=? WHERE id=?", (packed(existing), value["id"]))
        return
    db.execute(
        "INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?)",
        (value["id"], value["role"], value["base"]["sha256"], packed(value), value["created"]),
    )


def approve_version(db, value, branch, expected):
    put_version(db, value)
    scope = (value["role"], value["base"]["sha256"], branch)
    if expected:
        updated = db.execute(
            "UPDATE branches SET head=? WHERE role=? AND base=? AND name=? AND head=?",
            (value["id"], *scope, expected),
        ).rowcount
    else:
        updated = db.execute("INSERT OR IGNORE INTO branches VALUES(?,?,?,?)", (*scope, value["id"])).rowcount
    if not updated:
        db.execute(
            "INSERT INTO events(run_id,at,kind,payload) VALUES(?,?,?,?)",
            (
                value["run_id"],
                now(),
                "branch_head_conflict",
                packed({"branch": branch, "retained_version": value["id"]}),
            ),
        )


def put_assessment(db, value):
    db.execute(
        "INSERT OR REPLACE INTO assessments VALUES(?,?,?,?,?)",
        (value["id"], value["role"], value["version"], packed(value), value["created"]),
    )


def from_training(catalog, row, *, allow_missing=False):
    root = catalog.store.artifact_directory(row, "train")
    prepared = catalog.store.artifact_directory(row, "prepare")
    selected = load_json(root / "selected-model.json")
    from lf_tools.artifacts import verify

    missing = []
    try:
        verify(root / "reload")
    except (ValueError, OSError):
        if not allow_missing:
            raise
        missing.append("reload")
    adapter = Path(selected["adapter"])
    training = root / "training"
    manifest = load_json(training / "manifest.json")
    rel = adapter.relative_to(training).as_posix()
    files = {
        name: manifest["files"][rel + "/" + name]
        for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
        if rel + "/" + name in manifest["files"]
    }
    try:
        if adapter_files(adapter) != files:
            raise ValueError("选中检查点与训练结束清单指纹不同。")
    except (ValueError, OSError):
        if not allow_missing:
            raise
        missing.append("选中检查点文件或指纹")
    spec = row["spec"]
    if not selected["base"].get("revision"):
        from .training import local_origin

        repo, rev = local_origin(selected["base"])
        if repo and rev:
            selected["base"].update(repo_id=repo, revision=rev)
    return {
        "id": root.name,
        "run_id": root.name,
        "role": catalog.role_for_spec(spec),
        "created": row["created"],
        "name": f"{spec.get('branch', 'main')} · {root.name[:8]}",
        "base": selected["base"],
        "adapter": selected["adapter"],
        "files": files,
        "method": load_json(prepared / "preparation.json")["method"],
        "bundle_root": str(prepared),
        "parent": spec.get("parent_version") or None,
        "dataset": spec.get("dataset_id") or "",
        "recipe": str(load_json(prepared / "preparation.json")["native_yaml"]),
        "loss": selected.get("best_eval_loss"),
        "status": "已重载" if not missing else "历史文件待修复",
        "missing": missing,
    }
