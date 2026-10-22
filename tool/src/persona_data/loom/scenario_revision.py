"""One explicitly approved opening repair, without resetting the source budget.

Unchanged conversations keep their exact text and replay their original review.
The repaired slot has a new identity, a new fit review and a new attempt budget.
"""
from pathlib import Path

from ..models import digest
from .contracts import PersonaSpec, ScenarioPlan
from .data_versions import FIT_KEYS, _optional, _source_plan
from .optimization_carry import carry_unchanged
from .optimization_versions import fork_scenarios
from .pilot import quota_slots, run_binding
from .planning import PILOT_USER_CONTRACT, PlanFit
from .store import file_hash, write_json, write_rows


class UnchangedPlans:
    """Hide only the explicitly repaired slot from existing unchanged-data APIs."""

    def __init__(self, store, excluded):
        self.store, self.excluded = store, set(excluded)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def objects(self, kind):
        rows = self.store.objects(kind)
        return [r for r in rows if r["id"] not in self.excluded] if kind == "plan" else rows


def validate_revision(store, raw, seen=None):
    receipt = store.get("plan_revision", raw["id"])
    binding = store.get("scenario_revision_binding", receipt["recipe_id"])
    approval = binding["approval"]
    parent = store.get("plan", approval["source_plan_id"])
    fields = {"id", "run_fingerprint", "opening"}
    if (approval.get("approved") is not True or approval.get("actor") != "user"
            or receipt["binding_sha256"] != digest(binding)
            or receipt["plan_sha256"] != digest(raw)
            or approval["source_plan_sha256"] != digest(parent)
            or approval["source_run_fingerprint"] != parent["run_fingerprint"]
            or approval["original_opening"] != parent["opening"]
            or approval["replacement_opening"] != raw["opening"]
            or raw["run_fingerprint"] != binding["target_run_fingerprint"]
            or raw["id"] != binding["target_plan_id"]
            or {k: v for k, v in raw.items() if k not in fields}
            != {k: v for k, v in parent.items() if k not in fields}):
        raise ValueError("Scenario revision differs from the approved opening-only change")
    base, source_review, chain = _source_plan(store, parent, seen)
    if (receipt["source_plan_sha256"] != digest(parent)
            or receipt["source_review"] != source_review
            or receipt["source_reuse_chain"] != chain
            or receipt["base_plan"] != base):
        raise ValueError("Scenario revision source provenance changed")
    review = receipt["review"]
    call = store.get("teacher_call", review["call_id"])
    fit = PlanFit.model_validate(call["result"])
    if (review["plan_sha256"] != digest(raw) or review["slot_id"] != raw["id"]
            or any(review[k] != getattr(fit, k) or not review[k] for k in FIT_KEYS)
            or review["reason"] != fit.reason
            or call["purpose"] != "approved_scenario_revision_fit"
            or call.get("task_data_sha256") != receipt["review_input_sha256"]):
        raise ValueError("Scenario revision lacks its bound independent fit review")
    return raw, review, [receipt, *chain]


def prepare_revision(store, source_recipe, recipe, teacher, persona_id, approval):
    if (source_recipe.id == recipe.id or not recipe.pilot or not recipe.optimization
            or source_recipe.model_dump(exclude={"id"}) != recipe.model_dump(exclude={"id"})):
        raise ValueError("Opening repair requires distinct versions with identical constraints")
    source = store.get("run_binding", source_recipe.id)
    original = store.get("plan", approval["source_plan_id"])
    old_slots = {s["id"] for s in quota_slots(source_recipe)}
    source_plans = {p["id"]: p for p in store.objects("plan") if p["id"] in old_slots}
    accepted = {r["plan"]["id"]: r for r in store.objects("accepted") if r["plan"]["id"] in old_slots}
    rejected = [r for r in store.objects("attempt_outcome") if r["plan_id"] == original["id"]
                and r["recipe_id"] == source_recipe.id and r["status"] == "rejected"]
    if (approval.get("approved") is not True or approval.get("actor") != "user"
            or approval.get("target_recipe_id") != recipe.id
            or approval.get("target_recipe_sha256") != digest(recipe.model_dump(mode="json"))
            or approval.get("source_run_fingerprint") != source["id"]
            or approval.get("source_plan_sha256") != digest(original)
            or approval.get("original_opening") != original["opening"]
            or not approval.get("replacement_opening", "").strip()
            or approval["replacement_opening"] == original["opening"]):
        raise ValueError("Missing or changed explicit opening revision approval")
    if (set(source_plans) != old_slots or old_slots - set(accepted) != {original["id"]}
            or len({r["attempt"] for r in rejected}) != source_recipe.max_attempts_per_slot):
        raise ValueError("Repair requires exactly one exhausted slot and all other slots accepted")
    base, source_review, chain = _source_plan(store, original)
    target = run_binding(store, recipe, PersonaSpec.model_validate(store.get("persona", persona_id)), teacher)
    target_id = recipe.id + original["id"][len(source_recipe.id):]
    candidate = ScenarioPlan.model_validate({**original, "id": target_id, "run_fingerprint": target["id"],
                                            "opening": approval["replacement_opening"]})
    raw = candidate.model_dump(mode="json")
    binding = {
        "recipe_id": recipe.id, "source_recipe_id": source_recipe.id,
        "source_run_fingerprint": source["id"], "target_run_fingerprint": target["id"],
        "target_plan_id": target_id, "approval": approval,
        "source_plans_sha256": digest(source_plans), "source_accepted_sha256": digest(accepted),
        "source_rejections": rejected, "engine_sha256": file_hash(Path(__file__)),
        "scope": "one approved opening change; exact cached review replay for unchanged conversations",
        "sft_authorized_now": False}
    store.put("scenario_revision_binding", recipe.id, binding)
    # Exclusion is limited to the bound unaccepted source slot; every other
    # scenario still goes through the existing strict provenance verifier.
    unchanged = UnchangedPlans(store, {original["id"], target_id})
    fork_scenarios(unchanged, source_recipe, recipe, teacher, persona_id)
    reuse = carry_unchanged(unchanged, source_recipe, recipe, teacher, persona_id)
    if _optional(store, "plan_revision", target_id):
        validate_revision(store, store.get("plan", target_id))
    else:
        data = {
            "candidate": raw,
            "evidence": [store.get("evidence", e) for e in original["evidence_ids"]],
            "interactions": [store.get("interaction", i) for i in original["interaction_ids"]],
            "previous": [p for p in unchanged.objects("plan") if p["id"].startswith(recipe.id + ":")
                         and set(p["interaction_ids"]) & set(original["interaction_ids"])],
            "behavior": store.get("behavior", recipe.behavior_id),
            "run_fingerprint": target["id"], "revision_binding_sha256": digest(binding)}
        fit, call_id, _ = teacher.call("approved_scenario_revision_fit",
            "独立审核这个经过用户明确修订的情境。检查证据适配、独立情境、用户角色完整性、任务类别和历史能力。"
            "重点检查字数与内容约束的作用范围是否明确且能与角色规则同时满足。"
            "不因获得修订授权就默认通过，不预写角色回答。" + PILOT_USER_CONTRACT, data, PlanFit)
        audit = {"slot_id": target_id, "call_id": call_id, "plan_sha256": digest(raw),
                 "fact_selection": source_review["fact_selection"], **fit.model_dump()}
        store.put("plan_fit", digest(audit), audit)
        if not all(getattr(fit, key) for key in FIT_KEYS):
            raise ValueError("Revised scenario failed independent fit review: " + fit.reason)
        receipt = {
            "recipe_id": recipe.id, "source_recipe_id": source_recipe.id,
            "source_plan_id": original["id"], "plan_id": target_id,
            "binding_sha256": digest(binding), "plan_sha256": digest(raw),
            "source_plan_sha256": digest(original), "source_review": source_review,
            "source_reuse_chain": chain, "base_plan": base, "review": audit,
            "review_input_sha256": digest(data),
            "origin": "user_approved_opening_revision", "new_dialogue_required": True}
        store.put("plan_revision", target_id, receipt)
        store.put("plan", target_id, candidate)
        store.put("plan_provenance", target_id, {
            "call_id": call_id, "run_fingerprint": target["id"],
            "origin": "user_approved_opening_revision_not_teacher_plan_generation",
            "revision_receipt_sha256": digest(receipt)})
        validate_revision(store, raw)
    order = {s["id"]: i for i, s in enumerate(quota_slots(recipe))}
    plans = sorted((p for p in store.objects("plan") if p["id"] in order), key=lambda p: order[p["id"]])
    write_rows(store.root / (recipe.id + "-plans.jsonl"), plans)
    report = {"recipe_id": recipe.id, "planned": len(plans), "complete": len(plans) == len(order),
              "reused_dialogues": reuse["carried_dialogues"], "revised_plan_id": target_id,
              "run_fingerprint": target["id"], "human_calibrated": False, "sft_started": False}
    write_json(store.root / (recipe.id + "-plan-report.json"), report)
    return report


def export_revision_history(store, recipe, output):
    """Export source attempts, including the exhausted slot, inside the manifest."""
    binding = _optional(store, "scenario_revision_binding", recipe.id)
    if not binding:
        return set()
    receipt = store.get("plan_revision", binding["target_plan_id"])
    validate_revision(store, store.get("plan", binding["target_plan_id"]))
    write_json(output / "scenario-revision-binding.json", binding)
    write_rows(output / "plan-revisions.jsonl", [receipt])
    source_id = binding["source_recipe_id"]
    source_run = store.get("run_binding", source_id)
    write_json(output / "source-run-binding.json", source_run)
    calls = {receipt["source_review"]["call_id"], receipt["review"]["call_id"]}
    kinds = ("plan", "plan_provenance", "plan_fit", "accepted", "generated", "actor_style", "turn_review",
             "review_provenance", "attempt_outcome", "dialogue_checkpoint", "suffix_repair",
             "technical_failure", "review_protocol_failure", "quality_issue")
    for kind in kinds:
        rows = []
        for row in store.connection.execute("SELECT id,payload FROM objects WHERE kind=? ORDER BY id", (kind,)):
            value = store.get(kind, row["id"])
            identifiers = [row["id"], value.get("recipe_id", ""), value.get("slot_id", ""),
                           value.get("plan_id", ""), value.get("record_id", ""),
                           value.get("target_record_id", ""), (value.get("plan") or {}).get("id", "")]
            if not any(i == source_id or i.startswith(source_id + ":") for i in identifiers):
                continue
            rows.append({"object_id": row["id"], "value": value})
            calls.update(value.get("generation_call_ids", []))
            if value.get("call_id"):
                calls.add(value["call_id"])
        write_rows(output / ("source-" + kind.replace("_", "-") + ".jsonl"), rows)
    calls.update(row["id"] for row in store.connection.execute("SELECT id,payload FROM objects WHERE kind='teacher_call'")
                 if source_run["id"] in row["payload"])
    return calls
