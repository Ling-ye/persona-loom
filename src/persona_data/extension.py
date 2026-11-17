"""Immutable base-sample lineage for append-only persona builds."""
from copy import deepcopy

from .models import AdapterError


def load_base(store, config, build_id, splits):
    base = store.build(build_id)
    if not base or base["character"] != config.character.id or base["status"] != "completed":
        raise AdapterError("invalid_base_build", "Base must be a completed build of the selected character")
    snapshot = base["snapshot"]
    if snapshot.get("policy_version") != "persona-singing-v1" or snapshot.get("extension"):
        raise AdapterError("invalid_base_build", "Choose a standalone persona/singing base build")
    if snapshot.get("sources") != [s.model_dump() for s in config.selected()]:
        raise AdapterError("source_selection_changed", "Base sources must match the extension configuration")
    if any(splits.get(v) != s for v, s in snapshot["splits"].items()):
        raise AdapterError("base_split_changed", "Base source partitions are immutable")
    rows = store.samples(build_id)
    if len(rows) != base["target"]:
        raise AdapterError("invalid_base_build", "Incomplete base sample collection")
    ids = set(snapshot["evidence_ids"])
    evidence = store.evidence_for(config.character.id, snapshot["versions"])
    evidence = [e for e in evidence if e["id"] in ids]
    if {e["id"] for e in evidence} != ids:
        raise AdapterError("missing_evidence", "Base evidence is incomplete")
    return base, rows, evidence


def inherit_samples(store, build_id, base_build_id, rows):
    for row in rows:
        candidate = deepcopy(row["candidate"])
        candidate["slot_id"] = "base:" + base_build_id + ":" + candidate["slot_id"]
        candidate["inherited_from"] = {"build_id": base_build_id, "sample_id": row["id"]}
        store.save_sample(build_id, row["split"], candidate, row["review"], True, row["token_count"])
