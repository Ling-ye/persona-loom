"""Durable approval gates and process leases, independent of browser lifetime."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from persona_data.models import digest, now
from persona_data.loom.store import file_hash, write_json

from .contracts import ApprovalRecord, RunSpec, STAGES, StageResult


def process_identity(pid):
    try:
        # starttime prevents killing/reusing an unrelated process with a recycled PID.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


class RunStore:
    def __init__(self, home):
        self.home = Path(home).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS runs (
                  id TEXT PRIMARY KEY, spec TEXT NOT NULL, stage INTEGER NOT NULL DEFAULT 0,
                  status TEXT NOT NULL, lease TEXT, pid INTEGER, process_start TEXT,
                  error TEXT, created TEXT NOT NULL, parent_id TEXT);
                CREATE TABLE IF NOT EXISTS results (
                  run_id TEXT, stage TEXT, result TEXT NOT NULL, fingerprint TEXT NOT NULL,
                  PRIMARY KEY(run_id,stage));
                CREATE TABLE IF NOT EXISTS approvals (
                  run_id TEXT, stage TEXT, payload TEXT NOT NULL, PRIMARY KEY(run_id,stage));
                CREATE TABLE IF NOT EXISTS reused_stages (
                  run_id TEXT, stage TEXT, source_run_id TEXT NOT NULL, source_fingerprint TEXT NOT NULL,
                  artifact_run_id TEXT, PRIMARY KEY(run_id,stage));
                CREATE TABLE IF NOT EXISTS events (
                  seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, at TEXT, kind TEXT, payload TEXT);
                CREATE TABLE IF NOT EXISTS run_submissions(
                  role TEXT, key TEXT, request_hash TEXT NOT NULL, run TEXT NOT NULL, PRIMARY KEY(role,key));
            """)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.home / "runs.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def directory(self, run_id):
        if not run_id or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("Invalid run ID")
        return self.home / "runs" / run_id

    def create(self, spec: RunSpec, parent_id=None, *, submission=None):
        run_id = uuid.uuid4().hex
        with self.db() as db:
            db.execute("INSERT INTO runs(id,spec,status,created,parent_id,stage) VALUES(?,?,?,?,?,?)",
                       (run_id, spec.model_dump_json(), "pending", now(), parent_id,
                        STAGES.index("evaluate") if spec.evaluation_version else
                        STAGES.index("prepare") if spec.kind == "training" else
                        STAGES.index("research") if spec.kind == "dataset" and (spec.world or spec.build_mode == "auto") else 0))
            if submission:
                db.execute("INSERT INTO run_submissions VALUES(?,?,?,?)", (*submission,run_id))
        write_json(self.directory(run_id) / "spec.json", spec)
        return run_id

    def get(self, run_id):
        with self.db() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown run")
            result = dict(row)
            result["spec"] = json.loads(result["spec"])
            result["stage_name"] = STAGES[result["stage"]]
            result["results"] = {r["stage"]: {"result": json.loads(r["result"]), "fingerprint": r["fingerprint"]}
                for r in db.execute("SELECT * FROM results WHERE run_id=?", (run_id,))}
            result["approvals"] = {r["stage"]: json.loads(r["payload"])
                for r in db.execute("SELECT * FROM approvals WHERE run_id=?", (run_id,))}
            result["reused_stages"] = {r["stage"]: {
                "source_run_id": r["source_run_id"], "source_fingerprint": r["source_fingerprint"],
                "artifact_run_id": r["artifact_run_id"],
            } for r in db.execute("SELECT * FROM reused_stages WHERE run_id=?", (run_id,))}
        return result

    def list(self):
        with self.db() as db:
            return [dict(r) for r in db.execute("SELECT id,status,stage,created,parent_id FROM runs ORDER BY created DESC")]

    def event(self, run_id, kind, payload):
        with self.db() as db:
            db.execute("INSERT INTO events(run_id,at,kind,payload) VALUES(?,?,?,?)",
                       (run_id, now(), kind, json.dumps(payload, ensure_ascii=False)))

    def artifact_directory(self, row, stage):
        origin = row.get("reused_stages", {}).get(stage, {}).get("artifact_run_id")
        return self.directory(origin or row["id"])

    def fingerprint(self, run_id, result):
        row = self.get(run_id)
        hashes = artifact_hashes(self.artifact_directory(row, result.stage), result)
        return result_fingerprint(row["spec"], result, hashes)

    def verify(self, run_id):
        row = self.get(run_id)
        for stage in row["approvals"]:
            self.verify_stage(row, stage)
        return row

    def verify_stage(self, row, stage):
        result = StageResult.model_validate(row["results"][stage]["result"])
        hashes = artifact_hashes(self.artifact_directory(row, stage),result)
        actual = result_fingerprint(row["spec"],result,hashes)
        if actual != row["approvals"][stage]["fingerprint"]:
            raise ValueError(f"已确认的 {stage} 产物发生改变，请创建新版本。")

    def claim(self, run_id, *, recover_only=False):
        self.verify(run_id)
        lease = uuid.uuid4().hex
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            allowed = {"pending","interrupted"} if recover_only else {"pending","failed","interrupted","cancelled"}
            if row["status"] not in allowed:
                raise ValueError("任务已运行或正在等待确认。")
            db.execute("UPDATE runs SET status='running',lease=?,pid=NULL,process_start=NULL,error=NULL WHERE id=?",
                       (lease, run_id))
            write_json(self.directory(run_id)/"launch.json", {"lease":lease})
        self.event(run_id, "stage_started", {"stage": STAGES[row["stage"]], "lease": lease})
        return lease

    def attach(self, run_id, lease):
        with self.db() as db:
            updated = db.execute("UPDATE runs SET pid=?,process_start=? WHERE id=? AND lease=? AND status='running'",
                (os.getpid(), process_identity(os.getpid()), run_id, lease)).rowcount
        if not updated:
            raise RuntimeError("Worker lease is no longer valid")

    def finish(self, run_id, lease, result: StageResult, *, on_commit=None, automatic=False):
        fingerprint = self.fingerprint(run_id, result)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row["lease"] != lease or row["status"] != "running":
                raise RuntimeError("Lost worker lease")
            if STAGES[row["stage"]] != result.stage:
                raise RuntimeError("Worker returned the wrong stage")
            db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?)",
                       (run_id, result.stage, result.model_dump_json(), fingerprint))
            if on_commit:
                on_commit(db)
            if automatic:
                if result.stage not in {"research","pilot","dataset"} or json.loads(row["spec"]).get("build_mode") != "auto":
                    raise ValueError("自动确认仅适用于自动数据集任务。")
                approval = ApprovalRecord(run_id=run_id,stage=result.stage,fingerprint=fingerprint,
                                          accepted_at=now(),actor="automatic")
                db.execute("INSERT INTO approvals VALUES(?,?,?)",(run_id,result.stage,approval.model_dump_json()))
                if result.stage == "dataset":
                    db.execute("UPDATE runs SET status='completed',pid=NULL,process_start=NULL WHERE id=?",(run_id,))
                else:
                    db.execute("UPDATE runs SET stage=stage+1 WHERE id=?",(run_id,))
            else:
                status = "completed" if result.stage == "publish" else "awaiting_approval"
                db.execute("UPDATE runs SET status=?,pid=NULL,process_start=NULL WHERE id=?", (status, run_id))
        self.event(run_id, "stage_finished", {"stage": result.stage, "fingerprint": fingerprint})

    def fail(self, run_id, lease, error, status="failed", result=None):
        fingerprint = self.fingerprint(run_id, result) if result else None
        with self.db() as db:
            updated = db.execute(
                "UPDATE runs SET status=?,error=?,pid=NULL,process_start=NULL WHERE id=? AND lease=? AND status='running'",
                (status, error, run_id, lease)).rowcount
            if updated and result:
                db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?)",
                           (run_id, result.stage, result.model_dump_json(), fingerprint))
        if updated:
            self.event(run_id, status, {"error": error})

    def approve(self, run_id, fingerprint, *, on_commit=None, terminal=False, actor="user"):
        row = self.verify(run_id)
        stage = row["stage_name"]
        result = row["results"].get(stage)
        if not result or self.fingerprint(run_id, StageResult.model_validate(result["result"])) != fingerprint:
            raise ValueError("确认页面已过期，请刷新并查看当前产物。")
        approval = ApprovalRecord(run_id=run_id, stage=stage, fingerprint=fingerprint, accepted_at=now(), actor=actor)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            status = db.execute("SELECT status,stage FROM runs WHERE id=?", (run_id,)).fetchone()
            if status["status"] != "awaiting_approval" or status["stage"] != row["stage"]:
                raise ValueError("此阶段已确认或状态已改变。")
            saved = db.execute("SELECT fingerprint FROM results WHERE run_id=? AND stage=?", (run_id,stage)).fetchone()
            if not saved or saved["fingerprint"] != fingerprint:
                raise ValueError("确认页面已过期。")
            if on_commit:
                on_commit(db)
            db.execute("INSERT INTO approvals VALUES(?,?,?)", (run_id, stage, approval.model_dump_json()))
            if terminal:
                db.execute("UPDATE runs SET status='completed' WHERE id=?", (run_id,))
            else:
                db.execute("UPDATE runs SET stage=stage+1,status='pending' WHERE id=?", (run_id,))
        self.event(run_id, "approved", approval.model_dump())
        return approval

    def recover(self):
        with self.db() as db:
            for row in db.execute("SELECT * FROM runs WHERE status='running'").fetchall():
                if row["pid"] and process_identity(row["pid"]) == row["process_start"]:
                    continue
                # A process is attached immediately after spawning. Do not reclaim a fresh lease.
                from datetime import datetime, timezone
                marker = self.directory(row["id"]) / "launch.json"
                if not row["pid"] and marker.exists() and datetime.now(timezone.utc).timestamp() - marker.stat().st_mtime < 30:
                    continue
                db.execute("UPDATE runs SET status='interrupted',error='Worker exited; explicit resume required' WHERE id=?",
                           (row["id"],))


def artifact_hashes(root, result):
    hashes = {}
    for name, relative in result.artifacts.items():
        relative = Path(relative)
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid artifact: {name}")
        if path.name == "manifest.json":
            # Verify the files referenced by the manifest as well as the manifest itself.
            from lf_tools.artifacts import verify

            verify(path.parent)
        hashes[name] = file_hash(path)
    return hashes


def result_fingerprint(spec, result, hashes):
    return digest({"spec": spec, "result": result.model_dump(mode="json"), "files": hashes})
