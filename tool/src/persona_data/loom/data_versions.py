"""Verify unchanged inputs before carrying reviewed data across a planner-only fix.

Messages and annotations never change. New identities describe an explicit
metadata rewrite, and every carried conversation gets a fresh independent review.
"""
from pathlib import Path

from ..models import digest
from .context import student_prefix
from .contracts import BehaviorPack, DialogueRecord, PersonaSpec, ScenarioPlan, Transform
from .generation import deterministic_checks, review_dialogue
from .pilot import quota_slots, run_binding
from .planning import Planned
from .store import file_hash, write_json

FIT_KEYS = ("evidence_fit", "distinct_situation", "user_role_integrity", "category_fit", "history_skill_fit")
TURN_KEYS = ("factual_support", "reaction_fit", "body_style", "continuity", "customization",
             "chinese_naturalness", "responsive", "memory_consistency")


def _optional(store, kind, key):
    row = store.connection.execute("SELECT payload FROM objects WHERE kind=? AND id=?", (kind, key)).fetchone()
    return store.get(kind, key) if row else None


def _source_plan(store, raw, seen=None):
    """Resolve earlier scenario-only reuse without relabeling an old model call."""
    seen = set() if seen is None else seen
    if raw["id"] in seen:
        raise ValueError("Cyclic source-plan provenance")
    seen.add(raw["id"])
    if _optional(store, "plan_revision", raw["id"]):
        from .scenario_revision import validate_revision
        return validate_revision(store, raw, seen)
    receipt = _optional(store, "plan_reuse", raw["id"])
    if receipt:
        parent = store.get("plan", receipt["source_plan_id"])
        metadata = {"id", "run_fingerprint"}
        if receipt.get("scope") == "unchanged_reviewed_scenario_with_new_soft_user_style; no dialogue or dialogue-review reuse":
            old_pack = BehaviorPack.model_validate(store.get("behavior", parent["behavior_id"]))
            new_pack = BehaviorPack.model_validate(store.get("behavior", raw["behavior_id"]))
            if (new_pack.user_style is None or old_pack.id == new_pack.id
                    or old_pack.model_dump(exclude={"id", "user_style"})
                    != new_pack.model_dump(exclude={"id", "user_style"})
                    or parent["behavior_sha256"] != old_pack.fingerprint
                    or raw["behavior_sha256"] != new_pack.fingerprint):
                raise ValueError("Soft style scenario fork changed hard behavior rules")
            metadata |= {"behavior_id", "behavior_sha256"}
        if (receipt["plan_sha256"] != digest(raw) or receipt["source_plan_sha256"] != digest(parent)
                or raw["run_fingerprint"] != receipt["run_fingerprint"]
                or parent["run_fingerprint"] != receipt["source_run_fingerprint"]
                or {k: v for k, v in raw.items() if k not in metadata}
                != {k: v for k, v in parent.items() if k not in metadata}):
            raise ValueError("Changed reused source scenario")
        base, review, chain = _source_plan(store, parent, seen)
        if digest(receipt["source_review"]) != digest(review):
            raise ValueError("Source scenario review chain changed")
        return base, review, [receipt, *chain]
    provenance = store.get("plan_provenance", raw["id"])
    result = store.get("teacher_call", provenance["call_id"])["result"]
    proposal = next((p for p in result["plans"] if p["slot_id"] == raw["id"]), None) if "plans" in result else result
    proposal = Planned.model_validate(proposal)
    content = proposal.model_dump(mode="json", exclude={"slot_id", "fact_ids", "evidence_fit"})
    if proposal.slot_id != raw["id"] or any(raw[k] != v for k, v in content.items()):
        raise ValueError("Source scenario differs from its model result")
    reviews = [r for r in store.objects("plan_fit") if r["slot_id"] == raw["id"]
               and r["plan_sha256"] == digest(proposal.model_dump(mode="json")) and all(r.get(k) for k in FIT_KEYS)]
    if not reviews:
        raise ValueError("Missing independently approved source scenario")
    review = reviews[-1]
    refs = [store.get("interaction", i)["evidence_id"] for i in raw["interaction_ids"]]
    refs += [review["fact_selection"][i] for i in proposal.fact_ids]
    if raw["evidence_ids"] != list(dict.fromkeys(refs)):
        raise ValueError("Source scenario fact selection changed")
    return raw, review, []


def _source_dialogue(store, raw, source_plans, binding, pack):
    record = DialogueRecord.model_validate(raw)
    if (record.plan.model_dump(mode="json") != source_plans.get(record.plan.id)
            or record.persona_sha256 != binding["persona_sha256"] or record.failure_case_ids
            or record.supervised_assistant_indices != list(range(record.plan.turns))
            or not record.reviews or not all(r.accepted for r in record.reviews)
            or _optional(store, "accepted_segments", record.plan.id)):
        raise ValueError("Only unchanged, ordinary, fully reviewed source conversations can be carried")
    if any(h["record_id"] == record.id and not h["accepted"] for h in store.objects("human_review")):
        raise ValueError("A human rejected the source conversation")
    if deterministic_checks(record, pack, store):
        raise ValueError("Source conversation no longer satisfies its behavior pack")
    audit = store.get("turn_review", record.id)
    if (audit["record_sha256"] != digest(record.model_copy(update={"reviews": record.reviews[:-1]}).model_dump(mode="json"))
            or [t["assistant_index"] for t in audit["turns"]] != list(range(record.plan.turns))
            or any(not all(t[k] for k in TURN_KEYS) for t in audit["turns"])):
        raise ValueError("Source turn review is missing, failed or bound to changed content")
    styles = [s for s in store.objects("actor_style") if s["plan_id"] == record.plan.id
              and s["call_id"] in record.generation_call_ids]
    if sorted(s["assistant_index"] for s in styles) != list(range(record.plan.turns)):
        raise ValueError("Source actor receipts are incomplete")
    for style in styles:
        evidence = store.get("evidence", style["evidence_id"])
        if (style.get("source_quote_origin") != "canonical_evidence" or style["source_quote"] != evidence["quote"]
                or style["source_sha256"] != evidence["source_sha256"]
                or style["run_fingerprint"] != binding["id"] or style["evidence_id"] not in record.plan.evidence_ids):
            raise ValueError("Source actor provenance changed")
    return record, audit, styles


def carry_reviewed_data(store, source_recipe, recipe, teacher, persona_id, review_limit=None):
    from .contracts import BehaviorPack
    if (not source_recipe.pilot or not recipe.pilot or source_recipe.id == recipe.id
            or source_recipe.model_dump(exclude={"id"}) != recipe.model_dump(exclude={"id"})):
        raise ValueError("Carry requires distinct pilot versions with identical constraints")
    source = store.get("run_binding", source_recipe.id)
    if source["recipe"] != source_recipe.model_dump(mode="json"):
        raise ValueError("Source recipe changed")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    target = run_binding(store, recipe, persona, teacher)
    unchanged = set(source) - {"id", "recipe", "engine"}
    if (unchanged != set(target) - {"id", "recipe", "engine"}
            or any(source[k] != target[k] for k in unchanged)
            or set(source["engine"]) != set(target["engine"])
            or {k for k in source["engine"] if source["engine"][k] != target["engine"][k]} != {"planning.py"}):
        raise ValueError("Only a planner-only change with unchanged generation/review inputs permits carry")
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    old_slots = {s["id"]: s for s in quota_slots(source_recipe)}
    slots = {s["id"]: s for s in quota_slots(recipe)}
    source_plans = {p["id"]: p for p in store.objects("plan") if p["id"] in old_slots}
    plans = []
    for old in source_plans.values():
        if old["run_fingerprint"] != source["id"] or any(old[k] != old_slots[old["id"]][k]
                for k in ("split", "category", "turns", "family", "history_skill")):
            raise ValueError("Source scenario is from another run or quota")
        if old["turns"] > 1 and not any(v.strip() for v in old["development"]):
            raise ValueError("Source scenario violates the repaired development constraint")
        base, review, chain = _source_plan(store, old)
        new_id = recipe.id + old["id"][len(source_recipe.id):]
        new = ScenarioPlan.model_validate({**old, "id": new_id, "run_fingerprint": target["id"]})
        if any(getattr(new, k) != slots[new_id][k] for k in ("split", "category", "turns", "family", "history_skill")):
            raise ValueError("Target quota differs from carried scenario")
        receipt = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_plan_id": old["id"],
                   "plan_id": new_id, "source_plan_sha256": digest(old), "plan_sha256": digest(new.model_dump(mode="json")),
                   "source_run_fingerprint": source["id"], "run_fingerprint": target["id"],
                   "source_review": review, "source_reuse_chain": chain, "source_plan": old, "base_plan": base,
                   "scope": "unchanged_reviewed_plan_after_planner_only_fix", "changed_engine_files": ["planning.py"]}
        plans.append((new, receipt))
    originals = [r for r in store.objects("accepted") if r["plan"]["id"] in source_plans]
    dialogues = [_source_dialogue(store, r, source_plans, source, pack) for r in originals]
    reuse_binding = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id,
                     "source_run_binding": source, "target_run_fingerprint": target["id"],
                     "reuse_engine_sha256": file_hash(Path(__file__)),
                     "source_plans_sha256": digest(source_plans), "source_records_sha256": digest(originals)}
    store.put("data_reuse_binding", recipe.id, reuse_binding)
    for plan, receipt in plans:
        store.put("plan", plan.id, plan)
        store.put("plan_reuse", plan.id, receipt)
        store.put("plan_provenance", plan.id, {**store.get("plan_provenance", receipt["source_plan_id"]),
            "source_plan_id": receipt["source_plan_id"], "run_fingerprint": target["id"],
            "reuse_receipt_sha256": digest(receipt)})
    by_source = {receipt["source_plan_id"]: plan for plan, receipt in plans}
    processed = 0
    for old, source_audit, styles in dialogues:
        plan = by_source[old.plan.id]
        key = recipe.id + ":carry:" + digest([old.id, target["id"]])[:20]
        if _optional(store, "dialogue_reuse", key):
            continue
        if review_limit is not None and processed >= review_limit:
            break
        proof = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_record_id": old.id,
                 "source_record_sha256": digest(old.model_dump(mode="json")), "target_record_id": key,
                 "source_run_fingerprint": source["id"], "run_fingerprint": target["id"],
                 "reuse_engine_sha256": reuse_binding["reuse_engine_sha256"],
                 "scope": "verified_metadata_rebind_no_text_or_annotation_change"}
        candidate = old.model_copy(update={"id": key, "plan": plan, "reviews": [],
            "conversation_id": plan.id if old.conversation_id else None,
            "lineage": [*old.lineage, Transform(operation="rewrite", parent_ids=[old.id],
                actor="pipeline:verified_metadata_rebind_no_text_change", prompt_hash=digest(proof))]})
        if (candidate.messages != old.messages or candidate.annotations != old.annotations
                or [m for m in candidate.messages if m.role == "system"] != student_prefix(plan)):
            raise ValueError("Carried messages, memory rendering or annotations changed")
        for style in styles:
            updated = {**style, "plan_id": plan.id, "run_fingerprint": target["id"],
                       "source_plan_id": old.plan.id, "source_run_fingerprint": source["id"],
                       "metadata_rebind_receipt": digest(proof)}
            store.put("actor_style", digest(updated), updated)
        reviewed = DialogueRecord.model_validate(store.stage("carried_dialogue_review",
            {"proof": proof, "candidate": candidate.model_dump(mode="json"), "teacher": teacher.identity},
            lambda: review_dialogue(store, teacher, candidate)))
        fresh_audit = store.get("turn_review", reviewed.id)
        if (reviewed.model_dump(mode="json", exclude={"reviews"})
                != candidate.model_dump(mode="json", exclude={"reviews"})
                or fresh_audit["record_sha256"] != digest(candidate.model_dump(mode="json"))
                or [t["assistant_index"] for t in fresh_audit["turns"]] != list(range(plan.turns))):
            raise ValueError("Fresh review changed the carried record or omitted turns")
        accepted = reviewed.reviews[-1].accepted and all(all(t[k] for k in TURN_KEYS) for t in fresh_audit["turns"])
        if accepted:
            store.put("accepted", plan.id, reviewed)
        store.put("dialogue_reuse", key, {**proof, "source_record": old.model_dump(mode="json"),
            "source_turn_review": source_audit, "candidate_sha256": digest(candidate.model_dump(mode="json")),
            "target_record_sha256": digest(reviewed.model_dump(mode="json")), "accepted": accepted,
            "fresh_review": reviewed.reviews[-1].model_dump(mode="json"),
            "fresh_turn_review": fresh_audit, "human_review": False})
        processed += 1
    receipts = [r for r in store.objects("dialogue_reuse") if r["recipe_id"] == recipe.id]
    report = {"recipe_id": recipe.id, "carried_plans": len(plans), "source_dialogues": len(dialogues),
              "fresh_reviews_this_call": processed, "fresh_reviewed": len(receipts),
              "carried_dialogues_accepted": sum(r["accepted"] for r in receipts),
              "carried_dialogues_rejected": sum(not r["accepted"] for r in receipts),
              "complete": len(receipts) == len(dialogues), "run_fingerprint": target["id"],
              "new_dialogue_generations_claimed": 0, "human_calibrated": False}
    write_json(store.root / (recipe.id + "-carry-report.json"), report)
    return report
