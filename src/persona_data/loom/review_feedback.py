"""Combine bound primary and secondary turn findings for causal repairs."""
from copy import deepcopy
from ..models import digest

KEYS = ("factual_support", "reaction_fit", "body_style", "continuity", "customization",
        "chinese_naturalness", "responsive", "memory_consistency")


def effective_turn_review(store, record_id):
    audit = deepcopy(store.get("turn_review", record_id))
    for decision in store.objects("character_data_review"):
        secondary = decision.get("second_review")
        if decision["record_id"] != record_id or not secondary:
            continue
        primary_record = store.get("reviewed", record_id)
        second_record = store.get("reviewed", secondary["record_id"])
        other = store.get("turn_review", secondary["record_id"])
        if (digest(primary_record) != decision["record_sha256"]
                or digest(second_record) != secondary["sha256"]
                or second_record["messages"] != primary_record["messages"]
                or second_record["plan"] != primary_record["plan"]
                or other["record_sha256"] != digest({**second_record, "reviews": []})
                or [x["assistant_index"] for x in audit["turns"]] !=
                   [x["assistant_index"] for x in other["turns"]]):
            raise RuntimeError("Secondary review binding changed; repair is unsafe")
        for target, row in zip(audit["turns"], other["turns"], strict=True):
            for key in KEYS:
                target[key] = target[key] and row[key]
            for key in ("reasons", "unsupported_claims"):
                target[key] = list(dict.fromkeys(target[key] + row[key]))
        voice = other.get("voice_assessment", {})
        if voice.get("decision") in {"generic", "caricature"} or voice.get("relationship_fit") is False:
            audit["voice_assessment"] = deepcopy(voice)
        audit.setdefault("secondary_review_sources", []).append({
            "record_id": secondary["record_id"], "sha256": secondary["sha256"]})
    return audit


def admission_decisions(store, decision):
    yield decision
    secondary = decision.get("second_review")
    if secondary:
        provenance = store.get("review_provenance", secondary["record_id"])
        rows = [x for x in store.objects("unified_review")
                if x["record_id"] == secondary["record_id"] and x["call_id"] == provenance["call_id"]]
        if len(rows) != 1:
            raise RuntimeError("Missing bound secondary admission")
        yield rows[0]["judgment"]
