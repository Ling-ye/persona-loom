"""Export receipts whose association is the SQLite key, absent from their body."""
import json
import tempfile
from pathlib import Path

from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
from persona_data.models import digest, now

data = Path("data/Isekaijoucho/pilot-v2")
probe = data / "user-style-probe-r15-v1"
output = data / "user-style-probe-receipts-r15-v1"
assert probe.exists() and not output.exists()
parent_manifest = json.loads((probe / "manifest.json").read_text())
for name, sha in parent_manifest["files"].items():
    assert file_hash(probe / name) == sha
existing = {r["id"]: r for r in read_rows(probe / "calls.jsonl")}
receipts, calls, refs = {}, {}, set()
with Store("workspace/loom-pilot-v2-r15", read_only=True) as store:
    for kind in ("review_provenance", "turn_review", "plan_provenance"):
        rows = [{"object_id": r["id"], "payload": json.loads(r["payload"]), "payload_sha256": r["sha256"]}
                for r in store.connection.execute("SELECT id,payload,sha256 FROM objects WHERE kind=? AND id LIKE ?",
                                                  (kind, "custom_strict_v1-pilot-v2-r15:%"))]
        for row in rows:
            assert digest(row["payload"]) == row["payload_sha256"]
            if row["payload"].get("call_id"):
                refs.add(row["payload"]["call_id"])
        receipts[kind] = rows
    for key in refs:
        call = {"id": key, **store.get("teacher_call", key)}
        if key in existing:
            assert call == existing[key]
        calls[key] = call
result = {"recorded_at": now(), "parent_probe_manifest_sha256": file_hash(probe / "manifest.json"),
    "scope": "Raw receipt export supplement; no generation, new review or content change",
    "reason": "Controller's body-text filter omitted receipt associations stored only as SQLite object keys",
    "receipt_counts": {k: len(v) for k, v in receipts.items()}, "raw_calls": len(calls),
    "newly_archived_call_ids": sorted(set(calls) - set(existing)),
    "network_calls": 0, "parent_artifact_unchanged": True}
with tempfile.TemporaryDirectory(prefix=".receipt-supplement-", dir=data) as temporary:
    stage = Path(temporary)
    for kind, rows in receipts.items():
        write_rows(stage / (kind + ".jsonl"), rows)
    write_rows(stage / "calls.jsonl", [calls[k] for k in sorted(calls)])
    write_json(stage / "report.json", result)
    (stage / "exporter.py").write_bytes(Path(__file__).read_bytes())
    write_json(stage / "manifest.json", {"kind": "key_associated_receipt_export",
        "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
    stage.rename(output)
print(json.dumps(result))
