"""Export a reviewed record collection offline, preserving all provenance."""
import hashlib
import json
from pathlib import Path

from .supervision import supervised_indices


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_records(records_path, output):
    records_path, output = Path(records_path), Path(output)
    if output.exists():
        raise ValueError("Use a new dataset snapshot directory")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids, groups, splits = set(), {}, {}
    for row in rows:
        key = row.get("sample_id", row.get("id"))
        if not key or key in ids:
            raise ValueError("Missing or duplicate sample ID")
        ids.add(key)
        if row.get("split") not in ("train", "validation", "test"):
            raise ValueError("Every record requires an explicit split")
        supervised_indices(row)
        if row.get("review", {}).get("accepted") is False:
            raise ValueError("Rejected record cannot enter an export")
        group = row.get("group_id", row.get("source_group_id"))
        if group:
            if group in groups and groups[group] != row["split"]:
                raise ValueError("Source group crosses splits")
            groups[group] = row["split"]
        if row["split"] != "test":
            mode = row.get("supervision", "all_assistant")
            splits.setdefault(f"{row['split']}_{mode}", []).append({"messages": row["messages"]})
    if not rows or not any(r["split"] == "train" for r in rows):
        raise ValueError("No training records")
    output.mkdir(parents=True)
    # Byte-identical source retains failure history, evidence and independent review records.
    (output / "records.jsonl").write_bytes(records_path.read_bytes())
    info = {}
    for name, data in splits.items():
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
        info[name] = {
            "file_name": f"{name}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        }
    (output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    manifest = {
        "schema_version": 1, "source_sha256": sha(records_path), "counts": {
            split: sum(r["split"] == split for r in rows) for split in ("train", "validation", "test")},
        "files": {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
        "requires_per_sample_supervision": True,
        "usage": "Import records.jsonl with lf-tools prepare. Do not concatenate supervision variants.",
        "quality_review": "Preserved from source; export does not certify persona quality.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest
