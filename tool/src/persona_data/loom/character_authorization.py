"""Hash-bound delegated data review, deliberately separate from human model evaluation."""
import json
from pathlib import Path

from ..models import digest
from .character import character_for


def register_authorization(store, recipe, path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    character = character_for(store, recipe=recipe)
    if (value.get("kind") != "character_data_authorization_v1"
            or value.get("origin") != "current_conversation_user_message"
            or not value.get("user_statement", "").strip()
            or value.get("reviewer") != "agent"
            or value.get("model_human_review_authorized") is not False
            or set(value.get("scopes", [])) != {"data_calibration", "data_admission"}
            or value.get("recipe_sha256") != digest(recipe.model_dump(mode="json"))
            or value.get("character_sha256") != character.fingerprint):
        raise ValueError("Missing or mismatched explicit delegated data authorization")
    ident = "character-authorization-" + digest(value)
    store.put("character_authorization", ident, value)
    return ident


def authorization_at(store, recipe, ident, scope):
    value = store.get("character_authorization", ident)
    character = character_for(store, recipe=recipe)
    if (ident != "character-authorization-" + digest(value)
            or value.get("kind") != "character_data_authorization_v1"
            or value.get("origin") != "current_conversation_user_message"
            or value.get("reviewer") != "agent" or not value.get("user_statement", "").strip()
            or value.get("model_human_review_authorized") is not False
            or scope not in value.get("scopes", [])
            or value.get("recipe_sha256") != digest(recipe.model_dump(mode="json"))
            or value.get("character_sha256") != character.fingerprint):
        raise ValueError("Delegated authorization is missing, stale, or belongs to another production version")
    return value


def delegated_fields(store, recipe, reviewer, authorization_id, scope):
    if reviewer == "human":
        if authorization_id:
            raise ValueError("Human reviews must not claim an agent authorization")
        return {}
    if reviewer != "agent" or not authorization_id:
        raise ValueError("Agent review requires explicit bound authorization")
    authorization_at(store, recipe, authorization_id, scope)
    return {"reviewer": "agent", "authorization_id": authorization_id, "scope": scope,
            "recipe_sha256": digest(recipe.model_dump(mode="json")),
            "character_sha256": character_for(store, recipe=recipe).fingerprint,
            "method": "delegated_text_review", "human_model_evaluation": False}


def verify_sample_receipt(store, recipe, receipt):
    from .pilot import quota_slots
    expected = {s["id"] for s in quota_slots(recipe)[:12]}
    if (receipt.get("recipe_id") != recipe.id or receipt.get("character_id") != recipe.character_id
            or receipt.get("recipe_sha256") != digest(recipe.model_dump(mode="json"))
            or receipt.get("character_sha256") != character_for(store, recipe=recipe).fingerprint
            or set(receipt.get("plan_ids", [])) != expected):
        raise ValueError("Sample approval belongs to another version or slot set")
    if receipt.get("reviewer") == "agent":
        authorization_at(store, recipe, receipt.get("authorization_id"), "data_admission")
    elif receipt.get("reviewer") != "human":
        raise ValueError("Unknown sample reviewer")
    decisions = {d["record_id"]: d for d in receipt["decisions"]}
    if len(decisions) != 12 or not receipt["approved"] or not all(d["accepted"] for d in decisions.values()):
        raise ValueError("Unresolved sample rejection")
    if recipe.production:
        from .character_data_review import first_pass_report
        report = first_pass_report(store, recipe, [store.get("accepted", key) for key in expected])
        if report["first_pass"] < recipe.production.pilot_first_pass_minimum:
            raise ValueError("Pilot first-pass qualification changed or is missing")
    for plan_id in expected:
        record = store.get("accepted", plan_id)
        decision = decisions.get(record["id"], {})
        if (decision.get("record_sha256") != digest(record)
                or receipt["records"].get(record["id"]) != digest(record)
                or not decision.get("reason", "").strip()):
            raise ValueError("Reviewed sample changed after approval")
    return receipt


def verify_calibration_receipt(store, recipe, receipt):
    if receipt.get("reviewer", "human") != "agent":
        return receipt  # Historical human receipts retain their serialized shape.
    authorization_at(store, recipe, receipt.get("authorization_id"), "data_calibration")
    binding = receipt["binding"]
    if binding["recipe_sha256"] != digest(recipe.model_dump()):
        raise ValueError("Calibration recipe changed")
    pairs = receipt.get("agent_labels", [])
    multi = receipt.get("multi_turn_reviews", [])
    if (not receipt.get("approved_for_expansion") or len(pairs) != recipe.calibration_pairs
            or len(multi) != recipe.calibration_dialogues or not all(r["accepted"] for r in multi)
            or not all(r.get("original_accepted") is True for r in pairs)):
        raise ValueError("Unresolved delegated calibration rejection")
    records = {r["id"]: r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")}
    expected = {ident: digest(record) for ident, record in records.items()}
    if not expected or receipt.get("record_hashes") != expected:
        raise ValueError("Calibration lacks exact immutable bindings for all release records")
    if recipe.production and len(records) != sum(recipe.targets.values()):
        raise ValueError("Production calibration requires the complete dataset")
    if "selection_coverage_id" in binding:
        from .calibration_coverage import verify_selection_coverage
        coverage = receipt.get("selection_coverage", {})
        verify_selection_coverage(store, recipe, list(records.values()), coverage,
                                  binding["release_manifest_sha256"])
        if (coverage["id"] != binding["selection_coverage_id"]
                or set(coverage["multi"]) != {r["id"] for r in multi}):
            raise ValueError("Calibration receipt selection differs from audited coverage")
    return receipt


def verify_data_reviews(store, recipe, records):
    from .character_data_review import DataJudgment, audit_input, validate_judgment
    character = character_for(store, recipe=recipe)
    reviews = store.objects("character_data_review")
    optimized = bool(recipe.optimization and recipe.optimization.efficiency)
    replay_cache = {}
    for record in records:
        matching = [r for r in reviews if r["record_id"] == record["id"]]
        if not matching or any(not r["accepted"] for r in matching):
            raise ValueError("Missing or unresolved delegated data decision: " + record["id"])
        if optimized and not any(r.get("audit_round") == "admission" for r in matching):
            raise ValueError("Missing optimized primary admission")
        for review in matching:
            authorization_at(store, recipe, review["authorization_id"], "data_admission")
            if optimized:
                from .audit_replay import verify_optimized_data_review
                try:
                    verify_optimized_data_review(store, recipe, record, review, cache=replay_cache)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError("Delegated decision differs from recorded audit replay: "
                                     + record["id"] + ": " + str(exc)) from exc
                continue
            call = store.get("teacher_call", review["call_id"])
            inputs = {**audit_input(store, character, record), "audit_round": review["audit_round"]}
            identity = {k: call[k] for k in ("model", "effort", "backend", "external_tools", "service_tier",
                "efficiency_policy_sha256", "worker_profile", "worker_instructions_sha256") if k in call}
            if (review["record_sha256"] != digest(record)
                    or review["recipe_sha256"] != digest(recipe.model_dump(mode="json"))
                    or review["character_sha256"] != character.fingerprint
                    or call["purpose"] != "character_delegated_admission_v1"
                    or digest(inputs) != review["input_sha256"] or identity != review["teacher"]
                    or call["task_data_sha256"] != review["input_sha256"]
                    or call["prompt_sha256"] != review["prompt_sha256"]
                    or digest(call["prompt"]) != review["prompt_sha256"]
                    or any(call["result"][k] != review[k] for k in ("accepted", "reason", "voice", "turns", "functional_only"))):
                raise ValueError("Delegated decision differs from the actual audit call")
            validate_judgment(DataJudgment.model_validate(call["result"]), record)
            if recipe.production and store.get("run_binding", recipe.id)["teacher"] != identity:
                raise ValueError("Delegated reviewer differs from the frozen teacher")
    return True


def verify_production_admission(store, recipe, records):
    """Shared gate for release, standalone experiment export and archive export."""
    from .character_production import check_production_records
    receipts = [r for r in store.objects("character_sample_review") if r["recipe_id"] == recipe.id]
    if not receipts or any(not r["approved"] for r in receipts):
        raise ValueError("Production export requires resolved twelve-sample admission")
    for receipt in receipts:
        verify_sample_receipt(store, recipe, receipt)
    current = {r["id"]: digest(r) for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")}
    if {r["id"]: digest(r) for r in records} != current:
        raise ValueError("Export records differ from qualified production records")
    check_production_records(store, recipe, records, complete=True)
    verify_data_reviews(store, recipe, records)
