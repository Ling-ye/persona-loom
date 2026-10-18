"""Hash-bound external judgments; independent validation gates every final call."""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from .generator import CodexCLI
from .models import Generation
from .models import digest as backend_digest
from .scoring_v2 import GradeBatch, aggregate_pair, calibration_gate, validate_batch
from .scoring_v2_workspace import frozen, read, sha
from .workspace_paths import codex_command


class AuditedCodexCLI(CodexCLI):
    @contextmanager
    def _staging(self):
        with super()._staging() as stage:
            try:
                yield stage
            finally:
                output = Path(stage) / "output.json"
                if output.exists():
                    folder = self.workspace / "backend-raw"
                    folder.mkdir(exist_ok=True)
                    number = len(list(folder.glob("output-*.json"))) + 1
                    shutil.copyfile(output, folder / f"output-{number:03d}.json")


def strict_schema():
    schema = GradeBatch.model_json_schema()
    def walk(value):
        if isinstance(value, dict):
            if value.get("type") == "object":
                value["additionalProperties"] = False
                value["required"] = list(value.get("properties", {}))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(schema)
    return schema


def authorize(workspace, instruction):
    workspace.verify_protocol()
    preview_path = workspace.path / "external-review-preview.json"
    preview = read(preview_path)
    if not instruction.strip() or preview["protocol_sha256"] != sha(workspace.path / "protocol.json"):
        raise ValueError("Actual human authorization must refer to a current concrete preview")
    value = {"status": "authorized", "granted_by": "actual_user", "verbatim_user_instruction": instruction,
             "preview_sha256": sha(preview_path), "protocol_sha256": preview["protocol_sha256"],
             "judge_model": "gpt-6.1-sol", "reasoning_effort": "xhigh",
             "scopes": ["validation", "final"], "final_requires_validation_pass": True,
             "same_input_retries_maximum": 2}
    frozen(workspace.path / "consent.json", value)
    workspace.archive([workspace.path / "consent.json"])
    return {"status": "authorized_for_frozen_preview", "final_requires_validation_pass": True}


def check_authorization(workspace, phase):
    workspace.verify_protocol()
    consent_path = workspace.path / "consent.json"
    if not consent_path.exists():
        raise ValueError("No new-round actual-user external consent; no requests may be sent")
    consent = read(consent_path)
    preview_path = workspace.path / "external-review-preview.json"
    if (consent.get("status") != "authorized" or consent.get("granted_by") != "actual_user"
            or consent["preview_sha256"] != sha(preview_path)
            or consent["protocol_sha256"] != sha(workspace.path / "protocol.json")
            or consent["judge_model"] != "gpt-6.1-sol" or consent["reasoning_effort"] != "xhigh"
            or phase not in consent["scopes"]):
        raise ValueError("Wrong consent, model, prompt version or scope")
    preview = read(preview_path)
    gate_path = workspace.path / "calibration-gate.json"
    if gate_path.exists():
        gate = read(gate_path)
        if phase == "final" and not gate.get("eligible"):
            raise ValueError("Failed or stale validation cannot authorize final grading")
        if (gate["protocol_sha256"] != sha(workspace.path / "protocol.json")
                or gate["validation_grades_sha256"] != sha(workspace.path / "validation-aggregated.json")
                or gate["validation_labels_sha256"] != sha(workspace.path / "human/validation-labels.json")):
            raise ValueError("Consumed independent validation bindings were changed")
        designated = {p["id"] for p in read(workspace.path / "materials.json")["pairs"]
                      if p["phase"] == "validation" and p["designated_same_name"]}
        expected = calibration_gate(read(workspace.path / "validation-aggregated.json")["rows"],
                                    workspace.labels("validation"), designated)
        if any(gate.get(key) != val for key, val in expected.items()):
            raise ValueError("Calibration gate differs from its actual human labels and scores")
    if phase == "validation":
        if len(workspace.labels("validation")) != 16:
            raise ValueError("All sixteen actual validation labels must exist privately")
    elif phase == "final":
        if not gate_path.exists():
            raise ValueError("No independent validation result")
        gate = read(gate_path)
        if not gate["eligible"]:
            raise ValueError("Failed or stale validation cannot authorize final grading")
    else:
        raise ValueError("Unknown grading scope")
    return preview, consent


def state(workspace, request, status_, **extra):
    value = {"id": request["id"], "phase": request["phase"], "status": status_, **extra}
    with workspace.connect() as con:
        con.execute("INSERT OR REPLACE INTO v2_tasks VALUES(?,?,?)",
                    (request["id"], status_, json.dumps(value, ensure_ascii=False)))


def grade_request(workspace, request, backend_factory=None):
    preview, consent = check_authorization(workspace, request["phase"])
    approved = next((r for r in preview["requests"] if r["id"] == request["id"]), None)
    if approved != request:
        raise ValueError("Request is not byte-equivalent to the approved preview")
    request_hash = backend_digest(["gpt-6.1-sol", "xhigh", request["prompt"], strict_schema(), False])
    folder = workspace.path / "ratings" / request["id"]
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "ratings.json"
    bindings = {"protocol_sha256": sha(workspace.path / "protocol.json"),
                "consent_sha256": sha(workspace.path / "consent.json"),
                "request_sha256": request_hash, "judge_model": "gpt-6.1-sol",
                "reasoning_effort": "xhigh", "human_verified": False, "search": False}
    aliases = read(workspace.path / "profile.json")["self_aliases"]
    if cache.exists():
        value = read(cache)
        if any(value.get(k) != v for k, v in bindings.items()):
            raise ValueError("Cached judgment is bound to a different protocol/input/consent")
        grade = GradeBatch.model_validate(value["result"])
        validate_batch(grade, request["pairs"], aliases)
        persist_ratings(workspace, request, grade, request_hash)
        state(workspace, request, "completed_from_cache")
        return grade
    command = codex_command(workspace.root)
    config = Generation(model="gpt-6.1-sol", reasoning_effort="xhigh", command=command,
                        timeout_seconds=900, capacity_retries=0)
    teacher = (backend_factory or AuditedCodexCLI)(config, folder / "cache")
    teacher_cache = folder / "cache/teacher" / (request_hash + ".json")
    receipts = list(folder.glob("retry-*.json"))
    if len(receipts) >= 3:
        raise ValueError("Persisted unchanged-input retry budget exhausted")
    state(workspace, request, "running", request_sha256=request_hash)
    for attempt in range(len(receipts), 3):
        try:
            grade = teacher.generate(request["prompt"], GradeBatch, search=False)
            validate_batch(grade, request["pairs"], aliases)
            if backend_factory is None and not teacher_cache.exists():
                raise ValueError("Backend request hash differs from audited input hash")
        except Exception as exc:
            history = folder / "rejected"
            history.mkdir(exist_ok=True)
            raw_file = history / f"output-{attempt:03d}.json"
            if teacher_cache.exists():
                teacher_cache.replace(raw_file)
            value = {"request_sha256": request_hash, "attempt": attempt + 1,
                     "error_type": type(exc).__name__, "error": str(exc),
                     "input_unchanged": True, "rubric_unchanged": True,
                     "model": "gpt-6.1-sol", "effort": "xhigh",
                     "raw_output": str(raw_file.relative_to(workspace.path)) if raw_file.exists() else None,
                     "backend_raw_preserved_separately": True}
            frozen(folder / f"retry-{attempt:03d}.json", value)
            state(workspace, request, "rejected_attempt", **value)
            if attempt == 2:
                state(workspace, request, "failed", error=str(exc))
                raise RuntimeError("Three identical-input attempts failed; no invalid grade accepted") from exc
            continue
        value = {**bindings, "id": request["id"], "display_order": request["order"],
                 "result": grade.model_dump()}
        frozen(cache, value)
        persist_ratings(workspace, request, grade, request_hash)
        state(workspace, request, "completed", request_sha256=request_hash)
        workspace.archive([cache])
        return grade
    raise RuntimeError("Unreachable exhausted request")


def persist_ratings(workspace, request, grade, request_hash):
    with workspace.connect() as con:
        for row in grade.ratings:
            payload = row.model_dump_json()
            old = con.execute("SELECT payload FROM v2_auto_ratings WHERE pair_id=? AND display_order=? AND sha256=?",
                              (row.id, request["order"], request_hash)).fetchone()
            if old and old[0] != payload:
                raise ValueError("Conflicting immutable rating already exists in database")
            con.execute("INSERT OR IGNORE INTO v2_auto_ratings VALUES(?,?,?,?)",
                        (row.id, request["order"], request_hash, payload))


def aggregate_phase(workspace, phase):
    requests = workspace.requests(phase)
    orders = {0: {}, 1: {}}
    for request in requests:
        file = workspace.path / "ratings" / request["id"] / "ratings.json"
        value = read(file)
        expected_hash = backend_digest(["gpt-6.1-sol", "xhigh", request["prompt"], strict_schema(), False])
        if (value["protocol_sha256"] != sha(workspace.path / "protocol.json")
                or value["consent_sha256"] != sha(workspace.path / "consent.json")
                or value["request_sha256"] != expected_hash
                or value["judge_model"] != "gpt-6.1-sol" or value["reasoning_effort"] != "xhigh"):
            raise ValueError("Wrong cached rating bindings")
        grade = GradeBatch.model_validate(value["result"])
        validate_batch(grade, request["pairs"], read(workspace.path / "profile.json")["self_aliases"])
        for row in grade.ratings:
            if row.id in orders[request["order"]]:
                raise ValueError("Duplicate pair/order")
            orders[request["order"]][row.id] = row
    expected = {r["id"] for r in read(workspace.path / "materials.json")["pairs"] if r["phase"] == phase}
    if set(orders[0]) != expected or set(orders[1]) != expected:
        raise ValueError("Incomplete paired display orders cannot be summarized")
    rows = [aggregate_pair(orders[0][key], orders[1][key]) for key in sorted(expected)]
    value = {"version": "persona-preference-v2.0", "phase": phase, "protocol_sha256": sha(workspace.path / "protocol.json"),
             "rows": rows, "raw_ratings_sha256": {r["id"]: sha(workspace.path / "ratings" / r["id"] / "ratings.json") for r in requests}}
    frozen(workspace.path / f"{phase}-aggregated.json", value)
    workspace.archive([workspace.path / f"{phase}-aggregated.json"])
    return value


def grade_phase(workspace, phase, backend_factory=None):
    check_authorization(workspace, phase)
    if phase == "validation" and (workspace.path / "calibration-gate.json").exists():
        gate = read(workspace.path / "calibration-gate.json")
        if gate["protocol_sha256"] != sha(workspace.path / "protocol.json"):
            raise ValueError("Previously consumed validation belongs to another rubric")
        return gate
    requests = workspace.requests(phase)
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(grade_request, workspace, request, backend_factory) for request in requests]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError("Incomplete scoring; preserved caches can resume unchanged inputs: " + "; ".join(errors))
    result = aggregate_phase(workspace, phase)
    if phase == "validation":
        designated = {p["id"] for p in read(workspace.path / "materials.json")["pairs"]
                      if p["phase"] == "validation" and p["designated_same_name"]}
        gate = calibration_gate(result["rows"], workspace.labels("validation"), designated)
        gate.update(protocol_sha256=sha(workspace.path / "protocol.json"),
                    validation_grades_sha256=sha(workspace.path / "validation-aggregated.json"),
                    validation_labels_sha256=sha(workspace.path / "human/validation-labels.json"),
                    automatic_persona_primary_enabled=gate["eligible"],
                    status="passed" if gate["eligible"] else "diagnostic_only_failed")
        frozen(workspace.path / "calibration-gate.json", gate)
        workspace.archive([workspace.path / "calibration-gate.json"])
        return gate
    return {"status": "completed", "pair_count": len(result["rows"]), "latest_model": "v8"}
