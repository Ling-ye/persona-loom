"""Append-only experiment evidence store, separate from legacy benchmark databases.

Inference runs may grow while incomplete; their identity and existing responses
cannot change. Completed records are immutable. Reports do not infer missing scores.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

KIND = "persona-v3-experiments"
SCHEMA_VERSION = 1


def now():
    return datetime.now(UTC).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_value(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _json_lines(raw, allow_partial=False):
    lines = raw.decode("utf-8-sig").splitlines()
    result = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if allow_partial and index == len(lines) - 1 and not raw.endswith(b"\n"):
                return result, True
            raise
    return result, False


def inference_snapshot(directory):
    """Read only run metadata and outputs; never open a case/prompts file."""
    directory = Path(directory).resolve()
    meta_path, response_path = directory / "run.json", directory / "responses.jsonl"
    for _ in range(3):
        before = meta_path.read_bytes()
        metadata = json.loads(before.decode("utf-8-sig"))
        raw = response_path.read_bytes() if response_path.exists() else b""
        if before == meta_path.read_bytes():
            responses, partial = _json_lines(raw, allow_partial=metadata["status"] != "completed")
            ids = [r.get("id") for r in responses]
            if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
                raise ValueError("Inference snapshot contains empty/duplicate response IDs")
            if metadata["status"] == "completed":
                if metadata.get("count") != len(responses):
                    raise ValueError("Completed run count does not match actual response count")
                if metadata.get("responses_sha256") != hashlib.sha256(raw).hexdigest():
                    raise ValueError("Completed response file checksum mismatch")
            return metadata, responses, partial, hashlib.sha256(raw).hexdigest()
    raise RuntimeError("Inference metadata changed repeatedly during snapshot; retry later")


def exposure_scope(metadata):
    path = metadata.get("cases_path", "").lower()
    if "sealed" in Path(path).name:
        return "sealed_evaluation"
    if "benchmarks/isekaijoucho-v" in path.replace("\\", "/"):
        return "exposed_legacy"
    if "dev" in Path(path).name:
        return "development"
    return "unclassified"


def comparison_conditions(metadata):
    settings = metadata.get("settings", {})
    return {
        "cases_sha256": metadata.get("cases_sha256"),
        "precision": settings.get("infer_dtype"),
        "template": settings.get("template"),
        "enable_thinking": settings.get("enable_thinking"),
        "decode": metadata.get("decode"),
        "retrieval": metadata.get("retrieval"),
        "suffix_repair": metadata.get("suffix_repair"),
        "agent": metadata.get("agent"),
        "history_policy": metadata.get("history_policy"),
        "model_config_sha256": metadata.get("model_config_sha256"),
        "exposure_scope": exposure_scope(metadata),
    }


def _inference_identity(metadata):
    return {
        key: metadata.get(key)
        for key in (
            "cases_sha256",
            "cases_path",
            "settings",
            "adapter_sha256",
            "adapter_config_sha256",
            "decode",
            "versions",
            "source_script_sha256",
            "model_config_sha256",
            "model_files_sha256",
            "retrieval",
            "suffix_repair",
            "agent",
            "history_policy",
        )
    }


DDL = """
CREATE TABLE store_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE protocols(
 protocol_sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
 payload TEXT NOT NULL, imported_at TEXT NOT NULL);
CREATE TABLE inference_runs(
 run_id TEXT PRIMARY KEY, source_path TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
 identity_sha256 TEXT NOT NULL, conditions_sha256 TEXT NOT NULL, exposure_scope TEXT NOT NULL,
 status TEXT NOT NULL, metadata_sha256 TEXT NOT NULL, metadata TEXT NOT NULL,
 response_file_sha256 TEXT NOT NULL, response_count INTEGER NOT NULL, partial_tail INTEGER NOT NULL,
 imported_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE run_protocols(
 run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 protocol_sha256 TEXT NOT NULL REFERENCES protocols(protocol_sha256),
 association TEXT NOT NULL, PRIMARY KEY(run_id,protocol_sha256));
CREATE TABLE responses(
 run_id TEXT NOT NULL REFERENCES inference_runs(run_id), response_id TEXT NOT NULL,
 case_id TEXT NOT NULL, turn INTEGER NOT NULL, payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(run_id,response_id));
CREATE TABLE metrics(
 metric_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 source_path TEXT NOT NULL, payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 metric_version TEXT, imported_at TEXT NOT NULL, UNIQUE(run_id,source_path));
CREATE TABLE training_runs(
 training_id TEXT PRIMARY KEY, source_path TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
 identity_sha256 TEXT NOT NULL, status TEXT NOT NULL, payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 adapter_sha256 TEXT, parent_adapter_sha256 TEXT, imported_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE paired_judges(
 judge_id TEXT PRIMARY KEY, source_path TEXT UNIQUE NOT NULL, status TEXT NOT NULL,
 identity_sha256 TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, manifest TEXT NOT NULL,
 left_run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 right_run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 result_sha256 TEXT, result TEXT, scale TEXT, mock INTEGER NOT NULL,
 imported_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE judge_ratings(
 judge_id TEXT NOT NULL REFERENCES paired_judges(judge_id), run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 response_id TEXT NOT NULL, side TEXT NOT NULL, payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(judge_id,side,response_id), FOREIGN KEY(run_id,response_id) REFERENCES responses(run_id,response_id));
CREATE TABLE selections(
 selection_id TEXT PRIMARY KEY, source_path TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
 basis TEXT NOT NULL, reason TEXT NOT NULL, adapter_sha256 TEXT NOT NULL,
 payload TEXT NOT NULL, imported_at TEXT NOT NULL);
CREATE TABLE import_events(
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT NOT NULL, entity_id TEXT NOT NULL,
 source_sha256 TEXT NOT NULL, at TEXT NOT NULL, UNIQUE(entity_type,entity_id,source_sha256));
"""


FACT_DDL = """
CREATE TABLE IF NOT EXISTS fact_audits(
 audit_id TEXT PRIMARY KEY, source_path TEXT UNIQUE NOT NULL, status TEXT NOT NULL,
 identity_sha256 TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, manifest TEXT NOT NULL,
 result_sha256 TEXT, result TEXT, model TEXT NOT NULL, effort TEXT NOT NULL,
 includes_sealed INTEGER NOT NULL, imported_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fact_audit_runs(
 audit_id TEXT NOT NULL REFERENCES fact_audits(audit_id),
 run_id TEXT NOT NULL REFERENCES inference_runs(run_id), run_name TEXT NOT NULL,
 response_file_sha256 TEXT NOT NULL, PRIMARY KEY(audit_id,run_id));
CREATE TABLE IF NOT EXISTS fact_ratings(
 audit_id TEXT NOT NULL REFERENCES fact_audits(audit_id), run_id TEXT NOT NULL REFERENCES inference_runs(run_id),
 response_id TEXT NOT NULL, judgment_key TEXT NOT NULL, verdict TEXT NOT NULL,
 payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(audit_id,run_id,response_id), FOREIGN KEY(run_id,response_id) REFERENCES responses(run_id,response_id));
CREATE TABLE IF NOT EXISTS fact_reviews(
 review_id TEXT PRIMARY KEY, audit_id TEXT NOT NULL REFERENCES fact_audits(audit_id),
 source_path TEXT UNIQUE NOT NULL, payload_sha256 TEXT NOT NULL, payload TEXT NOT NULL,
 imported_at TEXT NOT NULL);

"""


class ExperimentStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        tables = {row[0] for row in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables:
            if "store_meta" not in tables:
                self.db.close()
                raise ValueError("Refuse opening another application's database as experiment store")
            identity = self.db.execute("SELECT value FROM store_meta WHERE key='kind'").fetchone()
            version = self.db.execute("SELECT value FROM store_meta WHERE key='schema_version'").fetchone()
            if not identity or identity[0] != KIND or not version or version[0] != str(SCHEMA_VERSION):
                self.db.close()
                raise ValueError("Database kind mismatch")
        else:
            self.db.executescript(DDL)
            self.db.executemany(
                "INSERT INTO store_meta VALUES (?,?)",
                [("kind", KIND), ("schema_version", str(SCHEMA_VERSION))],
            )
            self.db.commit()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(FACT_DDL)
        self.db.execute("INSERT OR IGNORE INTO store_meta VALUES (?,?)", ("fact_extension_version", "1"))
        self.db.commit()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _event(self, kind, identity, checksum):
        self.db.execute(
            "INSERT OR IGNORE INTO import_events(entity_type,entity_id,source_sha256,at) VALUES (?,?,?,?)",
            (kind, identity, checksum, now()),
        )

    def import_protocol(self, path):
        path = Path(path).resolve()
        payload = read_json(path)
        checksum = hash_file(path)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO protocols VALUES (?,?,?,?,?)",
                (checksum, path.name, str(path), encode(payload), now()),
            )
            self._event("protocol", checksum, checksum)
        return checksum

    def import_inference(self, directory, protocol_sha256=None):
        directory = Path(directory).resolve()
        metadata, responses, partial, raw_sha = inference_snapshot(directory)
        source = str(directory)
        identity = hash_value(_inference_identity(metadata))
        run_id = f"{directory.name}:{hash_value(source)[:16]}"
        metadata_sha = hash_value(metadata)
        conditions_sha = hash_value(comparison_conditions(metadata))
        with self.db:
            old = self.db.execute("SELECT * FROM inference_runs WHERE source_path=?", (source,)).fetchone()
            if old:
                if old["identity_sha256"] != identity:
                    raise ValueError("Inference identity changed; use a new run directory")
                if old["status"] == "completed" and (
                    metadata_sha != old["metadata_sha256"] or raw_sha != old["response_file_sha256"]
                ):
                    raise ValueError("Completed inference run is immutable")
            existing = {
                row["response_id"]: row["payload_sha256"]
                for row in self.db.execute("SELECT * FROM responses WHERE run_id=? ORDER BY rowid", (run_id,))
            }
            new = {row["id"]: row for row in responses}
            if set(existing) - set(new):
                raise ValueError("Inference response log lost previously imported rows")
            if list(existing) != [row["id"] for row in responses[: len(existing)]]:
                raise ValueError("Existing response order changed; response log must be append-only")
            for response_id, prior_hash in existing.items():
                if prior_hash != hash_value(new[response_id]):
                    raise ValueError("Existing response content changed")
            if not old:
                self.db.execute(
                    "INSERT INTO inference_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        source,
                        directory.name,
                        identity,
                        conditions_sha,
                        exposure_scope(metadata),
                        metadata["status"],
                        metadata_sha,
                        encode(metadata),
                        raw_sha,
                        len(responses),
                        int(partial),
                        now(),
                        now(),
                    ),
                )
            elif old["status"] != "completed":
                self.db.execute(
                    "UPDATE inference_runs SET status=?,metadata_sha256=?,metadata=?,response_file_sha256=?,response_count=?,partial_tail=?,updated_at=? WHERE run_id=?",
                    (
                        metadata["status"],
                        metadata_sha,
                        encode(metadata),
                        raw_sha,
                        len(responses),
                        int(partial),
                        now(),
                        run_id,
                    ),
                )
            for response in responses:
                if response["id"] not in existing:
                    self.db.execute(
                        "INSERT INTO responses VALUES (?,?,?,?,?,?)",
                        (
                            run_id,
                            response["id"],
                            response["case_id"],
                            response["turn"],
                            hash_value(response),
                            encode(response),
                        ),
                    )
            if protocol_sha256:
                self.db.execute(
                    "INSERT OR IGNORE INTO run_protocols VALUES (?,?,?)",
                    (run_id, protocol_sha256, "analysis_context_not_claim_of_original_run_binding"),
                )
            self._event("inference", run_id, hash_value([metadata_sha, raw_sha]))
        return run_id

    def import_metrics(self, run_id, path):
        path = Path(path).resolve()
        payload, checksum = read_json(path), hash_file(path)
        run = self.db.execute("SELECT * FROM inference_runs WHERE run_id=?", (run_id,)).fetchone()
        if not run:
            raise ValueError("Metrics must reference an imported inference run")
        responses = [
            json.loads(row["payload"])
            for row in self.db.execute(
                "SELECT payload FROM responses WHERE run_id=? ORDER BY rowid", (run_id,)
            )
        ]
        if payload.get("input_sha256") != hash_value(responses):
            raise ValueError("Metrics do not bind to the imported response content/order")
        if payload.get("summary", {}).get("all", {}).get("count") != len(responses):
            raise ValueError("Metrics count does not cover the imported responses")
        if "details" in payload:
            detail_ids = [row.get("id") for row in payload["details"]]
            if len(detail_ids) != len(set(detail_ids)) or set(detail_ids) != {row["id"] for row in responses}:
                raise ValueError("Metric detail IDs must cover all imported responses exactly once")
        provenance_cases = payload.get("file_provenance", {}).get("cases", {}).get("sha256")
        if provenance_cases and provenance_cases != json.loads(run["metadata"]).get("cases_sha256"):
            raise ValueError("Metric case-file hash differs from the inference run")
        metrics_id = hash_value([run_id, str(path)])
        with self.db:
            old = self.db.execute(
                "SELECT payload_sha256 FROM metrics WHERE metric_id=?", (metrics_id,)
            ).fetchone()
            if old and old[0] != checksum:
                raise ValueError("Metrics artifact is immutable; use a new filename")
            self.db.execute(
                "INSERT OR IGNORE INTO metrics VALUES (?,?,?,?,?,?,?)",
                (
                    metrics_id,
                    run_id,
                    str(path),
                    checksum,
                    encode(payload),
                    payload.get("metric_version"),
                    now(),
                ),
            )
            self._event("metrics", metrics_id, checksum)
        return metrics_id

    def import_training(self, path):
        path = Path(path).resolve()
        payload = read_json(path)
        identity = hash_value(
            {key: payload.get(key) for key in ("config", "inputs", "versions", "preflight")}
        )
        checksum = hash_value(payload)
        source, training_id = str(path), f"{path.stem}:{hash_value(str(path))[:16]}"
        if payload["status"] == "completed" and not payload.get("adapter_sha256"):
            raise ValueError("Completed training requires an adapter checksum")
        parent = payload.get("inputs", {}).get("parent_adapter") or {}
        with self.db:
            old = self.db.execute("SELECT * FROM training_runs WHERE source_path=?", (source,)).fetchone()
            if old and (
                old["identity_sha256"] != identity
                or (old["status"] == "completed" and old["payload_sha256"] != checksum)
            ):
                raise ValueError("Training identity or completed result is immutable")
            if not old:
                self.db.execute(
                    "INSERT INTO training_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        training_id,
                        source,
                        path.stem,
                        identity,
                        payload["status"],
                        checksum,
                        encode(payload),
                        payload.get("adapter_sha256"),
                        parent.get("sha256"),
                        now(),
                        now(),
                    ),
                )
            elif old["status"] != "completed":
                self.db.execute(
                    "UPDATE training_runs SET status=?,payload_sha256=?,payload=?,adapter_sha256=?,updated_at=? WHERE training_id=?",
                    (
                        payload["status"],
                        checksum,
                        encode(payload),
                        payload.get("adapter_sha256"),
                        now(),
                        training_id,
                    ),
                )
            self._event("training", training_id, checksum)
        return training_id

    def import_judge(self, directory):
        directory = Path(directory).resolve()
        manifest = read_json(directory / "manifest.json")
        binding = manifest["binding"]
        paths = [str(Path(binding["inputs"][side]["path"]).resolve().parent) for side in ("left", "right")]
        inference = [
            self.db.execute("SELECT * FROM inference_runs WHERE source_path=?", (path,)).fetchone()
            for path in paths
        ]
        if any(row is None for row in inference):
            raise ValueError("Import both compared inference runs before the paired judge")
        for side, row in zip(("left", "right"), inference):
            if row["response_file_sha256"] != binding["inputs"][side]["sha256"]:
                raise ValueError("Judge response checksum differs from imported run")
        result = None
        checksum = None
        if manifest["status"] == "completed":
            path = directory / "result.json"
            checksum = hash_file(path)
            if manifest.get("result_sha256") != checksum:
                raise ValueError("Judge result checksum mismatch")
            result = read_json(path)
            if result.get("binding_sha256") != hash_value(binding):
                raise ValueError("Judge result binding mismatch")
            if bool(result.get("mock")) != bool(binding.get("mock")):
                raise ValueError("Mock/real judge status mismatch")
            for side, row in zip(("left", "right"), inference):
                ratings = result[side]
                ids = [rating["id"] for rating in ratings]
                expected = {
                    r[0]
                    for r in self.db.execute(
                        "SELECT response_id FROM responses WHERE run_id=?", (row["run_id"],)
                    )
                }
                if len(ids) != len(set(ids)) or set(ids) != expected or result.get("count") != len(ids):
                    raise ValueError("Judge ratings must cover each imported response exactly once")
        source = str(directory)
        judge_id = f"{directory.name}:{hash_value(source)[:16]}"
        identity, manifest_sha = hash_value(binding), hash_value(manifest)
        with self.db:
            old = self.db.execute("SELECT * FROM paired_judges WHERE source_path=?", (source,)).fetchone()
            if old and (
                old["identity_sha256"] != identity
                or (
                    old["status"] == "completed"
                    and (old["manifest_sha256"] != manifest_sha or old["result_sha256"] != checksum)
                )
            ):
                raise ValueError("Judge identity or completed result is immutable")
            values = (
                manifest["status"],
                manifest_sha,
                encode(manifest),
                checksum,
                encode(result) if result else None,
                result.get("scale") if result else None,
                now(),
            )
            if not old:
                self.db.execute(
                    "INSERT INTO paired_judges VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        judge_id,
                        source,
                        manifest["status"],
                        identity,
                        manifest_sha,
                        encode(manifest),
                        inference[0]["run_id"],
                        inference[1]["run_id"],
                        checksum,
                        encode(result) if result else None,
                        result.get("scale") if result else None,
                        int(bool(binding.get("mock"))),
                        now(),
                        now(),
                    ),
                )
            elif old["status"] != "completed":
                self.db.execute(
                    "UPDATE paired_judges SET status=?,manifest_sha256=?,manifest=?,result_sha256=?,result=?,scale=?,updated_at=? WHERE judge_id=?",
                    (*values, judge_id),
                )
            if result:
                for side, row in zip(("left", "right"), inference):
                    for rating in result[side]:
                        self.db.execute(
                            "INSERT OR IGNORE INTO judge_ratings VALUES (?,?,?,?,?,?)",
                            (judge_id, row["run_id"], rating["id"], side, hash_value(rating), encode(rating)),
                        )
            self._event("judge", judge_id, hash_value([manifest_sha, checksum]))
        return judge_id

    def import_selection(self, path):
        path = Path(path).resolve()
        payload = read_json(path)
        if any(
            not isinstance(payload.get(key), str) or not payload[key].strip()
            for key in ("basis", "reason", "adapter_sha256")
        ):
            raise ValueError("Selection needs explicit basis, reason and adapter_sha256")
        checksum = hash_file(path)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO selections VALUES (?,?,?,?,?,?,?,?)",
                (
                    checksum,
                    str(path),
                    checksum,
                    payload["basis"],
                    payload["reason"],
                    payload["adapter_sha256"],
                    encode(payload),
                    now(),
                ),
            )
            self._event("selection", checksum, checksum)
        return checksum

    def import_fact_audit(self, directory):
        directory = Path(directory).resolve()
        manifest = read_json(directory / "manifest.json")
        binding = manifest["binding"]
        run_lookup = {}
        for name, source in binding["runs"].items():
            row = self.db.execute(
                "SELECT * FROM inference_runs WHERE source_path=?",
                (str(Path(source["directory"]).resolve()),),
            ).fetchone()
            if row is None:
                raise ValueError("Import inference runs before their fact audit")
            if row["response_file_sha256"] != source["responses_sha256"]:
                raise ValueError("Fact audit response checksum differs from imported inference")
            if hash_value(source["metadata"]) != row["metadata_sha256"]:
                raise ValueError("Fact audit run metadata differs from imported inference")
            run_lookup[name] = row
        result, result_sha = None, None
        if manifest["status"] == "completed":
            result_sha = hash_file(directory / "result.json")
            if manifest.get("result_sha256") != result_sha:
                raise ValueError("Fact result checksum mismatch")
            result = read_json(directory / "result.json")
            if result.get("binding_sha256") != hash_value(binding):
                raise ValueError("Fact result binding mismatch")
            expected = {
                (name, row[0])
                for name, run in run_lookup.items()
                for row in self.db.execute(
                    "SELECT response_id FROM responses WHERE run_id=?", (run["run_id"],)
                )
            }
            actual = [(record["run"], record["response_id"]) for record in result["records"]]
            if (
                len(actual) != len(set(actual))
                or set(actual) != expected
                or result.get("responses") != len(actual)
            ):
                raise ValueError("Fact audit must map every imported response exactly once")
            shared = {}
            for record in result["records"]:
                run = run_lookup[record["run"]]
                original = self.db.execute(
                    "SELECT payload_sha256 FROM responses WHERE run_id=? AND response_id=?",
                    (run["run_id"], record["response_id"]),
                ).fetchone()[0]
                if record["raw_response_sha256"] != original:
                    raise ValueError("Fact rating raw response hash differs from stored response")
                key = record["judgment_key"]
                rating_hash = hash_value(record["rating"])
                if key in shared and shared[key] != rating_hash:
                    raise ValueError("Cached fact judgment key maps to inconsistent ratings")
                shared[key] = rating_hash
                if record["rating"].get("judgment_key") != key:
                    raise ValueError("Fact rating judgment key mismatch")
            if result.get("unique_judgments") != len(shared):
                raise ValueError("Fact unique judgment count mismatch")
        source = str(directory)
        audit_id = f"{directory.name}:{hash_value(source)[:16]}"
        identity, manifest_sha = hash_value(binding), hash_value(manifest)
        includes_sealed = int(
            any(row["exposure_scope"] == "sealed_evaluation" for row in run_lookup.values())
        )
        with self.db:
            old = self.db.execute("SELECT * FROM fact_audits WHERE source_path=?", (source,)).fetchone()
            if old and (
                old["identity_sha256"] != identity
                or (
                    old["status"] == "completed"
                    and (old["manifest_sha256"] != manifest_sha or old["result_sha256"] != result_sha)
                )
            ):
                raise ValueError("Fact audit identity or completed result is immutable")
            if not old:
                self.db.execute(
                    "INSERT INTO fact_audits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        audit_id,
                        source,
                        manifest["status"],
                        identity,
                        manifest_sha,
                        encode(manifest),
                        result_sha,
                        encode(result) if result else None,
                        binding["model"],
                        binding["effort"],
                        includes_sealed,
                        now(),
                        now(),
                    ),
                )
            elif old["status"] != "completed":
                self.db.execute(
                    "UPDATE fact_audits SET status=?,manifest_sha256=?,manifest=?,result_sha256=?,result=?,updated_at=? WHERE audit_id=?",
                    (
                        manifest["status"],
                        manifest_sha,
                        encode(manifest),
                        result_sha,
                        encode(result) if result else None,
                        now(),
                        audit_id,
                    ),
                )
            for name, row in run_lookup.items():
                self.db.execute(
                    "INSERT OR IGNORE INTO fact_audit_runs VALUES (?,?,?,?)",
                    (audit_id, row["run_id"], name, row["response_file_sha256"]),
                )
            if result:
                for record in result["records"]:
                    self.db.execute(
                        "INSERT OR IGNORE INTO fact_ratings VALUES (?,?,?,?,?,?,?)",
                        (
                            audit_id,
                            run_lookup[record["run"]]["run_id"],
                            record["response_id"],
                            record["judgment_key"],
                            record["rating"]["verdict"],
                            hash_value(record),
                            encode(record),
                        ),
                    )
            self._event("fact_audit", audit_id, hash_value([manifest_sha, result_sha]))
        return audit_id

    def import_fact_review(self, audit_id, path):
        path = Path(path).resolve()
        payload = read_json(path)
        audit = self.db.execute("SELECT * FROM fact_audits WHERE audit_id=?", (audit_id,)).fetchone()
        if audit is None or audit["status"] != "completed":
            raise ValueError("Fact review requires a completed audit")
        if payload.get("result_sha256") != audit["result_sha256"]:
            raise ValueError("Fact review result hash mismatch")
        if not payload.get("reviewer") or not payload.get("reviewer_type"):
            raise ValueError("Fact review needs explicit reviewer attribution")
        if payload.get("reviewer_type", "").startswith("AI") and payload.get("human_approved") is not False:
            raise ValueError("AI review must not imply human approval")
        result = json.loads(audit["result"])
        ratings = {record["judgment_key"]: record["rating"] for record in result["records"]}
        overrides = {}
        allowed = {
            "fully_supported",
            "partially_supported",
            "contradicted",
            "unknown",
            "no_answer",
            "insufficient_evidence",
        }
        for item in payload["reviews"]:
            key = item["judgment_key"]
            if key not in ratings or key in overrides:
                raise ValueError("Fact review has unknown/duplicate judgment key")
            if (
                item["raw_rating_sha256"] != hash_value(ratings[key])
                or item["raw_verdict"] != ratings[key]["verdict"]
            ):
                raise ValueError("Fact review must bind the preserved raw rating")
            if item["reviewed_verdict"] not in allowed or not item.get("reason"):
                raise ValueError("Fact review needs a valid categorical verdict and reason")
            expected = {(r["run"], r["response_id"]) for r in result["records"] if r["judgment_key"] == key}
            actual = [(r["run"], r["response_id"]) for r in item["applies_to"]]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise ValueError("Fact review must preserve all shared run mappings")
            overrides[key] = item["reviewed_verdict"]
        expected_summary = {}
        for name in {record["run"] for record in result["records"]}:
            records = [record for record in result["records"] if record["run"] == name]
            expected_summary[name] = {
                "responses": len(records),
                "raw_verdict_counts": dict(Counter(r["rating"]["verdict"] for r in records)),
                "reviewed_verdict_counts": dict(
                    Counter(overrides.get(r["judgment_key"], r["rating"]["verdict"]) for r in records)
                ),
                "changed_responses": sum(r["judgment_key"] in overrides for r in records),
            }
        if payload.get("summary_by_run") != expected_summary:
            raise ValueError("Fact review derived summary does not match its overrides")
        checksum = hash_file(path)
        with self.db:
            old = self.db.execute("SELECT * FROM fact_reviews WHERE source_path=?", (str(path),)).fetchone()
            if old and old["payload_sha256"] != checksum:
                raise ValueError("Fact review is immutable; save a new version at a new path")
            self.db.execute(
                "INSERT OR IGNORE INTO fact_reviews VALUES (?,?,?,?,?,?)",
                (checksum, audit_id, str(path), checksum, encode(payload), now()),
            )
            self._event("fact_review", checksum, checksum)
        return checksum

    def integrity(self):
        return {
            "sqlite_integrity": self.db.execute("PRAGMA integrity_check").fetchone()[0],
            "foreign_key_errors": [tuple(row) for row in self.db.execute("PRAGMA foreign_key_check")],
            "counts": {
                table: self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "protocols",
                    "inference_runs",
                    "responses",
                    "metrics",
                    "training_runs",
                    "paired_judges",
                    "judge_ratings",
                    "selections",
                    "fact_audits",
                    "fact_ratings",
                    "fact_reviews",
                )
            },
        }

    def snapshot(self, include_sealed=True):
        with self.db:
            if not self.db.in_transaction:
                self.db.execute("BEGIN")
            runs = [dict(row) for row in self.db.execute("SELECT * FROM inference_runs")]
            if not include_sealed:
                runs = [
                    row
                    for row in runs
                    if row["exposure_scope"] != "sealed_evaluation"
                    and "sealed" not in Path(row["source_path"]).name
                ]
            identities = [row["run_id"] for row in runs]
            placeholders = ",".join("?" for _ in identities) or "NULL"
            result = {"inference_runs": runs}
            for table in ("run_protocols", "responses", "metrics"):
                result[table] = [
                    dict(row)
                    for row in self.db.execute(
                        f"SELECT * FROM {table} WHERE run_id IN ({placeholders})", identities
                    )
                ]
            result["paired_judges"] = [
                dict(row)
                for row in self.db.execute(
                    f"SELECT * FROM paired_judges WHERE left_run_id IN ({placeholders}) AND right_run_id IN ({placeholders})",
                    identities + identities,
                )
            ]
            judges = [row["judge_id"] for row in result["paired_judges"]]
            judge_placeholders = ",".join("?" for _ in judges) or "NULL"
            result["judge_ratings"] = [
                dict(row)
                for row in self.db.execute(
                    f"SELECT * FROM judge_ratings WHERE judge_id IN ({judge_placeholders})", judges
                )
            ]
            for table in ("protocols", "training_runs", "selections"):
                result[table] = [dict(row) for row in self.db.execute(f"SELECT * FROM {table}")]
            fact_where = "" if include_sealed else " WHERE includes_sealed=0"
            result["fact_audits"] = [
                dict(row) for row in self.db.execute("SELECT * FROM fact_audits" + fact_where)
            ]
            audits = [row["audit_id"] for row in result["fact_audits"]]
            audit_placeholders = ",".join("?" for _ in audits) or "NULL"
            for table in ("fact_audit_runs", "fact_ratings"):
                result[table] = [
                    dict(row)
                    for row in self.db.execute(
                        f"SELECT * FROM {table} WHERE audit_id IN ({audit_placeholders}) AND run_id IN ({placeholders})",
                        audits + identities,
                    )
                ]
            result["fact_reviews"] = [
                dict(row)
                for row in self.db.execute(
                    f"SELECT * FROM fact_reviews WHERE audit_id IN ({audit_placeholders})", audits
                )
            ]
            return result
