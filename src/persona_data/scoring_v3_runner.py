"""Versioned, consent-bound v3 pairwise grading. No legacy validation reuse."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from .models import Generation
from .models import digest as backend_digest
from .scoring_v2_runner import AuditedCodexCLI
from .scoring_v2_workspace import frozen, read, sha
from .scoring_v3 import Batch, aggregate, gate, validate_batch
from .workspace_paths import codex_command


def strict_schema():
    schema = Batch.model_json_schema()
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(schema)
    return schema


def authorize(w, instruction):
    w.verify_protocol()
    preview = read(w.path / "external-review-preview.json")
    if not instruction.strip() or preview["protocol_sha256"] != sha(w.path / "protocol.json"):
        raise ValueError("Current concrete preview and actual new-round permission required")
    consent = {"status": "authorized", "reviewer": "actual_user", "verbatim_user_reply": instruction,
               "preview_sha256": sha(w.path / "external-review-preview.json"), "protocol_sha256": sha(w.path / "protocol.json"),
               "model": "gpt-6.1-sol", "effort": "xhigh", "scopes": ["validation", "final"],
               "final_requires_validation_pass": True, "maximum_application_retries": 2,
               "transport_reconnects_logged_separately": True}
    frozen(w.path / "consent.json", consent)
    w.archive([w.path / "consent.json"])
    return {"status": "authorized_for_exact_v3_preview"}


def authorization(w, phase):
    w.verify_protocol()
    file = w.path / "consent.json"
    if not file.exists():
        raise ValueError("No v3 actual-user consent; v2 consent does not cover changed prompts")
    consent = read(file)
    if (consent.get("reviewer") != "actual_user" or consent.get("status") != "authorized"
            or consent["protocol_sha256"] != sha(w.path / "protocol.json")
            or consent["preview_sha256"] != sha(w.path / "external-review-preview.json")
            or consent["model"] != "gpt-6.1-sol" or consent["effort"] != "xhigh" or phase not in consent["scopes"]):
        raise ValueError("Stale permission, wrong model or wrong external scope")
    if len(w.labels()) != 16:
        raise ValueError("All sixteen actual independent human choices required first")
    gate_path = w.path / "calibration-gate.json"
    if gate_path.exists():
        saved = read(gate_path)
        if (saved["protocol_sha256"] != sha(w.path / "protocol.json")
                or saved["labels_sha256"] != sha(w.path / "human/validation-labels.json")
                or saved["aggregated_sha256"] != sha(w.path / "validation-aggregated.json")):
            raise ValueError("Consumed validation labels or grades changed")
        designated = {p["id"] for p in read(w.path / "materials.json")["pairs"] if p["phase"] == "validation" and p["designated_same_name"]}
        expected = gate(read(w.path / "validation-aggregated.json")["rows"], w.labels(), designated)
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError("Validation gate no longer matches its actual inputs")
    if phase == "final" and (not gate_path.exists() or not read(gate_path)["eligible"]):
        raise ValueError("Failed or missing independent validation blocks all final requests")
    return read(w.path / "external-review-preview.json"), consent


def state(w, request, status, **extra):
    value = {"id": request["id"], "phase": request["phase"], "status": status, **extra}
    with w.connect() as con:
        con.execute("INSERT OR REPLACE INTO v3_tasks VALUES(?,?,?)", (request["id"], status, json.dumps(value, ensure_ascii=False)))


def store_ratings(w, request, batch, request_hash):
    with w.connect() as con:
        for row in batch.ratings:
            value = row.model_dump_json()
            existing = con.execute("SELECT payload FROM v3_auto_ratings WHERE id=? AND display_order=? AND request_sha256=?",
                                   (row.id, request["order"], request_hash)).fetchone()
            if existing and existing[0] != value:
                raise ValueError("Conflicting immutable original judgment")
            con.execute("INSERT OR IGNORE INTO v3_auto_ratings VALUES(?,?,?,?)", (row.id, request["order"], request_hash, value))


def bindings(w, request):
    return {"protocol_sha256": sha(w.path / "protocol.json"), "consent_sha256": sha(w.path / "consent.json"),
            "request_sha256": backend_digest(["gpt-6.1-sol", "xhigh", request["prompt"], strict_schema(), False]),
            "model": "gpt-6.1-sol", "effort": "xhigh", "display_order": request["order"], "search": False, "human_verified": False}


def grade_request(w, request, backend_factory=None):
    preview, _ = authorization(w, request["phase"])
    if next((r for r in preview["requests"] if r["id"] == request["id"]), None) != request:
        raise ValueError("Request differs from exact approved input")
    expected = bindings(w, request)
    folder = w.path / "ratings" / request["id"]
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "ratings.json"
    profile = read(w.path / "profile.json")
    if file.exists():
        value = read(file)
        if any(value.get(key) != item for key, item in expected.items()):
            raise ValueError("Cached judgment binding mismatch")
        result = Batch.model_validate(value["result"])
        validate_batch(result, request["pairs"], profile["aliases"], profile["known_name_cues"])
        store_ratings(w, request, result, expected["request_sha256"])
        state(w, request, "completed_from_cache")
        return result
    retries = sorted(folder.glob("retry-*.json"))
    if len(retries) >= 3:
        raise ValueError("Original-input application retry budget already exhausted")
    config = Generation(model="gpt-6.1-sol", reasoning_effort="xhigh",
                        command=codex_command(w.root),
                        timeout_seconds=900, capacity_retries=0)
    teacher = (backend_factory or AuditedCodexCLI)(config, folder / "cache")
    teacher_file = folder / "cache/teacher" / (expected["request_sha256"] + ".json")
    state(w, request, "running")
    for attempt in range(len(retries), 3):
        try:
            result = teacher.generate(request["prompt"], Batch, search=False)
            validate_batch(result, request["pairs"], profile["aliases"], profile["known_name_cues"])
            if backend_factory is None and not teacher_file.exists():
                raise ValueError("Backend hash does not match approved prompt/schema")
        except Exception as exc:
            rejected = folder / "rejected" / f"output-{attempt:03d}.json"
            rejected.parent.mkdir(exist_ok=True)
            if teacher_file.exists():
                teacher_file.replace(rejected)
            receipt = {"attempt": attempt + 1, "request_sha256": expected["request_sha256"], "error": str(exc),
                       "input_unchanged": True, "model_unchanged": True, "raw_output": str(rejected.relative_to(w.path)) if rejected.exists() else None}
            frozen(folder / f"retry-{attempt:03d}.json", receipt)
            state(w, request, "rejected_attempt", **receipt)
            if attempt == 2:
                state(w, request, "failed", error=str(exc))
                raise RuntimeError("Three identical-input attempts failed; invalid judgments rejected") from exc
            continue
        frozen(file, {**expected, "result": result.model_dump()})
        store_ratings(w, request, result, expected["request_sha256"])
        state(w, request, "completed")
        w.archive([file])
        return result
    raise RuntimeError("Exhausted retry budget")


def aggregate_phase(w, phase):
    authorization(w, phase)
    orders, hashes = {0: {}, 1: {}}, {}
    profile = read(w.path / "profile.json")
    for request in w.requests(phase):
        file = w.path / "ratings" / request["id"] / "ratings.json"
        value = read(file)
        if any(value.get(key) != item for key, item in bindings(w, request).items()):
            raise ValueError("Wrong cached raw output binding")
        batch = Batch.model_validate(value["result"])
        validate_batch(batch, request["pairs"], profile["aliases"], profile["known_name_cues"])
        hashes[request["id"]] = sha(file)
        for row in batch.ratings:
            if row.id in orders[request["order"]]:
                raise ValueError("Duplicate pair/order")
            orders[request["order"]][row.id] = row
    expected = {p["id"] for p in read(w.path / "materials.json")["pairs"] if p["phase"] == phase}
    if set(orders[0]) != expected or set(orders[1]) != expected:
        raise ValueError("Incomplete double-order grading")
    result = {"version": "persona-preference-v3.0", "phase": phase, "protocol_sha256": sha(w.path / "protocol.json"),
              "rows": [aggregate(orders[0][key], orders[1][key]) for key in sorted(expected)], "raw_sha256": hashes}
    file = w.path / f"{phase}-aggregated.json"
    frozen(file, result)
    w.archive([file])
    return result


def grade_phase(w, phase, backend_factory=None):
    authorization(w, phase)
    consumed = w.path / "calibration-gate.json"
    if phase == "validation" and consumed.exists():
        return read(consumed)
    labels_hash = sha(w.path / "human/validation-labels.json")
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(grade_request, w, request, backend_factory) for request in w.requests(phase)]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError("Incomplete grading, unchanged inputs can resume within original budget: " + "; ".join(errors))
    if labels_hash != sha(w.path / "human/validation-labels.json"):
        raise ValueError("Human labels changed while grading; no validation conclusion")
    result = aggregate_phase(w, phase)
    if phase == "validation":
        designated = {p["id"] for p in read(w.path / "materials.json")["pairs"] if p["phase"] == "validation" and p["designated_same_name"]}
        value = gate(result["rows"], w.labels(), designated)
        value.update(protocol_sha256=sha(w.path / "protocol.json"), labels_sha256=labels_hash,
                     aggregated_sha256=sha(w.path / "validation-aggregated.json"),
                     status="passed" if value["eligible"] else "diagnostic_only_failed")
        frozen(consumed, value)
        w.archive([consumed])
        return value
    return {"status": "completed", "retrospective_pairs": len(result["rows"]), "latest_model": "v8"}
