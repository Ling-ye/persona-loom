"""Append-only objects and restartable stages in a separate SQLite database."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ..models import digest, now


def payload(value):
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def factory_digest(value):
    """Factory receipts use compact JSON; do not substitute persona_data.digest."""
    import hashlib
    raw = value if isinstance(value, bytes) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(payload(r), ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class Store:
    def __init__(self, root, *, read_only=False):
        self.root = Path(root).resolve()
        if read_only:
            self.connection = sqlite3.connect((self.root / "loom.sqlite").as_uri() + "?mode=ro",
                                              uri=True, timeout=30)
            self.connection.row_factory = sqlite3.Row
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.root / "loom.sqlite", timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS objects (
                kind TEXT NOT NULL, id TEXT NOT NULL, sha256 TEXT NOT NULL,
                payload TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(kind,id));
            CREATE TABLE IF NOT EXISTS stages (
                id TEXT PRIMARY KEY, stage TEXT NOT NULL, input_sha256 TEXT NOT NULL,
                status TEXT NOT NULL, payload TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evaluation_usage (
                case_id TEXT PRIMARY KEY, reason TEXT NOT NULL, used_at TEXT NOT NULL);
        """)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def put(self, kind, key, value):
        value = payload(value)
        sha = digest(value)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO objects VALUES (?,?,?,?,?)",
                                    (kind, key, sha, json.dumps(value, ensure_ascii=False), now()))
            actual = self.connection.execute("SELECT sha256 FROM objects WHERE kind=? AND id=?",
                                             (kind, key)).fetchone()[0]
            if actual != sha:
                raise ValueError(f"Immutable object changed: {kind}/{key}; create a new version")
        return sha

    def get(self, kind, key):
        row = self.connection.execute("SELECT payload FROM objects WHERE kind=? AND id=?", (kind, key)).fetchone()
        if row is None:
            raise ValueError(f"Missing {kind}/{key}")
        return json.loads(row[0])

    def objects(self, kind):
        return [json.loads(r[0]) for r in self.connection.execute(
            "SELECT payload FROM objects WHERE kind=? ORDER BY id", (kind,))]

    def stage(self, name, inputs, operation):
        fingerprint = digest(payload(inputs))
        key = digest([name, fingerprint])
        row = self.stage_read(key)
        if row and row["status"] == "complete":
            return row["payload"]
        self.stage_start(key, name, fingerprint)
        try:
            result = payload(operation())
        except BaseException as exc:
            self.stage_finish(key, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                              {"error": type(exc).__name__ + ": " + str(exc)})
            raise
        self.stage_finish(key, "complete", result)
        return result

    def stage_read(self, key):
        row = self.connection.execute("SELECT * FROM stages WHERE id=?", (key,)).fetchone()
        return {**dict(row), "payload": json.loads(row["payload"])} if row else None

    def stage_start(self, key, name, fingerprint):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO stages VALUES (?,?,?,?,?,?)",
                                    (key, name, fingerprint, "running", "{}", now()))

    def stage_finish(self, key, status, result):
        with self.connection:
            self.connection.execute("UPDATE stages SET status=?,payload=?,updated_at=? WHERE id=?",
                                    (status, json.dumps(result, ensure_ascii=False), now(), key))

    def append_event(self, kind, value):
        value = {**payload(value), "sequence": self.connection.execute(
            "SELECT count(*) FROM objects WHERE kind=?", (kind,)).fetchone()[0]}
        self.put(kind, digest(value), value)
        return value

    def consume_evaluation(self, case_id, reason):
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO evaluation_usage VALUES (?,?,?)", (case_id, reason, now()))

    def used_evaluations(self):
        return {r[0] for r in self.connection.execute("SELECT case_id FROM evaluation_usage")}


@contextmanager
def writer_lock(root):
    """The OS releases this lock on a crash; incomplete stages can then resume."""
    import os
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
