from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import digest, now

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources(
 character TEXT, source TEXT, config TEXT NOT NULL, updated_at TEXT NOT NULL,
 PRIMARY KEY(character,source));
CREATE TABLE IF NOT EXISTS documents(
 id TEXT PRIMARY KEY, character TEXT NOT NULL, identity TEXT NOT NULL,
 UNIQUE(character,identity));
CREATE TABLE IF NOT EXISTS versions(
 id TEXT PRIMARY KEY, document_id TEXT REFERENCES documents(id), content_hash TEXT NOT NULL,
 payload TEXT NOT NULL, raw_path TEXT NOT NULL, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memberships(
 character TEXT, source TEXT, document_id TEXT REFERENCES documents(id),
 version_id TEXT REFERENCES versions(id), collected_at TEXT NOT NULL,
 PRIMARY KEY(character,source,document_id));
CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY, character TEXT, source TEXT, adapter TEXT,
 url TEXT, status TEXT, detail TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, character TEXT, kind TEXT, fingerprint TEXT,
 status TEXT, state TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS job_lookup ON jobs(character,kind,fingerprint,updated_at);
CREATE TABLE IF NOT EXISTS evidence(
 id TEXT PRIMARY KEY, character TEXT, version_id TEXT REFERENCES versions(id),
 kind TEXT, text TEXT, payload TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS builds(
 id TEXT PRIMARY KEY, character TEXT, snapshot TEXT, status TEXT,
 profile TEXT, target INTEGER, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS samples(
 id TEXT PRIMARY KEY, build_id TEXT REFERENCES builds(id), split TEXT,
 accepted INTEGER, candidate TEXT, review TEXT, token_count INTEGER, created_at TEXT);
CREATE INDEX IF NOT EXISTS sample_build ON samples(build_id,accepted);
"""


class Store:
    def __init__(self, workspace):
        self.root = Path(workspace)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "corpus.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        row = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if row and row[0] != "1":
            raise ValueError("Unsupported database schema version")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('schema_version','1')")
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS document_search USING fts5(version_id UNINDEXED, text)")
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False
        self.db.commit()

    def configure(self, config):
        with self.db:
            for source in config.sources:
                self.db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?)",
                                (config.character.id, source.id, source.model_dump_json(), now()))

    def event(self, char, source, adapter, url, status, detail=""):
        with self.db:
            self.db.execute("INSERT INTO events(character,source,adapter,url,status,detail,created_at) VALUES(?,?,?,?,?,?,?)",
                            (char, source, adapter, url, status, detail[:2000], now()))

    def save_document(self, char, source, document, raw):
        document_id = digest([char, document.identity])
        payload = document.model_dump_json()
        version_id = digest([document_id, payload])
        raw_hash = digest(raw.data)
        relative = Path("raw") / raw_hash[:2] / raw_hash
        raw_path = self.root / relative
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if not raw_path.exists():
            raw_path.write_bytes(raw.data)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO documents VALUES(?,?,?)",
                            (document_id, char, document.identity))
            new = self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?,?)",
                                 (version_id, document_id, digest(document.text), payload,
                                  str(relative), raw.fetched_at)).rowcount
            self.db.execute("INSERT OR REPLACE INTO memberships VALUES(?,?,?,?,?)",
                            (char, source, document_id, version_id, now()))
            if new and self.fts:
                self.db.execute("INSERT INTO document_search VALUES(?,?)", (version_id, document.text))
        return version_id

    def selected_documents(self, config, sources=None):
        sources = sources if sources is not None else config.selected()
        if not sources:
            return []
        mapping = {s.id: s for s in sources}
        marks = ",".join("?" for _ in mapping)
        rows = self.db.execute(
            f"""SELECT m.source,v.*,d.identity FROM memberships m
            JOIN versions v ON v.id=m.version_id JOIN documents d ON d.id=m.document_id
            WHERE m.character=? AND m.source IN ({marks}) ORDER BY m.collected_at DESC""",
            [config.character.id, *mapping],
        )
        versions = {}
        for row in rows:
            item = dict(row)
            item["document"] = json.loads(item.pop("payload"))
            item["source_ids"] = [row["source"]]
            if item["id"] in versions:
                versions[item["id"]]["source_ids"].append(row["source"])
            else:
                versions[item["id"]] = item
        # A document exposed through two channels uses one latest version, not two train examples.
        latest = {}
        for item in versions.values():
            key = item["document_id"]
            if key not in latest:
                latest[key] = item
            elif latest[key]["id"] == item["id"]:
                latest[key]["source_ids"] = sorted(set(latest[key]["source_ids"] + item["source_ids"]))
        return list(latest.values())

    def job(self, char, kind, fingerprint):
        row = self.db.execute(
            "SELECT * FROM jobs WHERE character=? AND kind=? AND fingerprint=? ORDER BY updated_at DESC LIMIT 1",
            (char, kind, fingerprint),
        ).fetchone()
        if row:
            value = dict(row)
            value["state"] = json.loads(value["state"])
            return value
        return None

    def save_job(self, char, kind, fingerprint, state, status="running", job_id=None):
        job_id = job_id or digest([char, kind, fingerprint, now()])
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?,?)",
                            (job_id, char, kind, fingerprint, status, json.dumps(state, ensure_ascii=False), now()))
        return job_id

    def generation_jobs(self, char, build_id, split=None):
        rows = self.db.execute("SELECT * FROM jobs WHERE character=? AND kind=\'generation_batch\' ORDER BY updated_at,id",
                               (char,))
        result = []
        for row in rows:
            item = dict(row)
            item["state"] = json.loads(item["state"])
            if item["state"]["build_id"] == build_id and (split is None or item["state"]["split"] == split):
                result.append(item)
        return sorted(result, key=lambda item: item["state"]["offset"])

    def put_evidence(self, char, version_id, item):
        evidence_id = digest([char, version_id, item["kind"], item["quote"]])
        item = item | {"id": evidence_id, "version_id": version_id}
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO evidence VALUES(?,?,?,?,?,?,?)",
                            (evidence_id, char, version_id, item["kind"], item["quote"],
                             json.dumps(item, ensure_ascii=False), now()))
        return item

    def evidence_for(self, char, version_ids):
        if not version_ids:
            return []
        rows = self.db.execute(
            "SELECT payload FROM evidence WHERE character=? AND version_id IN (" +
            ",".join("?" for _ in version_ids) + ") ORDER BY id",
            [char, *version_ids],
        )
        return [json.loads(row[0]) for row in rows]

    def build(self, build_id):
        row = self.db.execute("SELECT * FROM builds WHERE id=?", (build_id,)).fetchone()
        if not row:
            return None
        return dict(row) | {"snapshot": json.loads(row["snapshot"]),
                            "profile": json.loads(row["profile"]) if row["profile"] else None}

    def save_build(self, build_id, char, snapshot, target, status="running", profile=None):
        old = self.build(build_id)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO builds VALUES(?,?,?,?,?,?,?,?)",
                            (build_id, char, json.dumps(snapshot, ensure_ascii=False), status,
                             json.dumps(profile if profile is not None else old["profile"] if old else None,
                                        ensure_ascii=False),
                             target, old["created_at"] if old else now(), now()))

    def samples(self, build_id, accepted=True):
        rows = self.db.execute(
            "SELECT * FROM samples WHERE build_id=?" + (" AND accepted=1" if accepted else "") +
            " ORDER BY created_at,id", (build_id,),
        )
        return [dict(r) | {"candidate": json.loads(r["candidate"]), "review": json.loads(r["review"])}
                for r in rows]

    def save_sample(self, build_id, split, candidate, review, accepted, token_count=0):
        sample_id = digest([build_id, candidate])
        with self.db:
            self.db.execute("""INSERT INTO samples VALUES(?,?,?,?,?,?,?,?)
                            ON CONFLICT(id) DO UPDATE SET
                            split=excluded.split, accepted=excluded.accepted, review=excluded.review,
                            token_count=excluded.token_count
                            WHERE samples.accepted=0""",
                            (sample_id, build_id, split, int(accepted), json.dumps(candidate, ensure_ascii=False),
                             json.dumps(review, ensure_ascii=False), token_count, now()))
        return sample_id

    def status(self, char=None):
        args = (char,) if char else ()
        where = " WHERE character=?" if char else ""
        counts = {}
        for table in ["documents", "versions", "evidence", "builds"]:
            if table == "versions" and char:
                count = self.db.execute(
                    "SELECT count(*) FROM versions v JOIN documents d ON d.id=v.document_id WHERE d.character=?",
                    args,
                ).fetchone()[0]
            else:
                count = self.db.execute(f"SELECT count(*) FROM {table}{where}", args).fetchone()[0]
            counts[table] = count
        counts["channels"] = [dict(r) for r in self.db.execute(
            f"SELECT character,source,adapter,status,count(*) AS count,max(created_at) AS last_seen FROM events{where}"
            " GROUP BY character,source,adapter,status", args)]
        counts["recent_issues"] = [dict(r) for r in self.db.execute(
            "SELECT source,adapter,url,status,detail,created_at FROM events "
            + ("WHERE character=? AND " if char else "WHERE ")
            + "status NOT IN (\'success\',\'filtered\') ORDER BY id DESC LIMIT 50", args)]
        counts["sample_counts"] = [dict(r) for r in self.db.execute(
            "SELECT s.build_id,s.split,s.accepted,count(*) AS count FROM samples s "
            "JOIN builds b ON b.id=s.build_id " + ("WHERE b.character=? " if char else "")
            + "GROUP BY s.build_id,s.split,s.accepted", args)]
        counts["builds_detail"] = [dict(r) for r in self.db.execute(
            f"SELECT id,character,status,target,updated_at FROM builds{where} ORDER BY updated_at DESC", args)]
        return counts

    def close(self):
        self.db.close()
