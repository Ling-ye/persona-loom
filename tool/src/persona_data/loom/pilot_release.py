"""Pilot-specific gates; logical conversations cannot be inflated by segmentation."""
from collections import Counter

from ..models import digest
from .pilot import SKILLS, natural_evidence, preflight, quota_slots, reservations
from .release import supervision_statistics


def validate_source_reuse(recipe, logical):
    """Production facts and legacy pilot interactions are different units."""
    usage = Counter(i for r in logical for i in r.plan.interaction_ids)
    if recipe.production:
        facts = Counter(r.plan.primary_fact_id for r in logical if r.plan.category == "knowledge")
        if None in facts or "" in facts:
            raise ValueError("Production knowledge needs a primary fact")
        if any(n > recipe.production.primary_fact_max_uses for n in facts.values()):
            raise ValueError("One primary fact supports too many knowledge scenarios")
        return {"interaction_uses": dict(usage), "primary_fact_uses": dict(facts),
                "source_reuse_policy": "production_primary_fact"}
    if any(n > recipe.pilot.max_interaction_uses for n in usage.values()):
        raise ValueError("One interaction supports too many logical scenarios")
    return {"interaction_uses": dict(usage)}


def validate_pilot_release(store, recipe, logical, records, lengths):
    if any(r["recipe_id"] == recipe.id and r.get("release_blocking") and r.get("status") == "open"
           for r in store.objects("quality_issue")):
        raise ValueError("Pilot has unresolved release-blocking quality issues")
    report = preflight(store, recipe)
    if not report["ready"]:
        raise ValueError("Pilot source prerequisites are incomplete")
    slots = {s["id"]: s for s in quota_slots(recipe)}
    if len(logical) != len(slots) or {r.plan.id for r in logical} != set(slots):
        raise ValueError("Pilot publication needs every distinct logical slot; partial runs stay in workspace")
    binding = store.get("run_binding", recipe.id)
    natural = natural_evidence(store)
    for r in logical:
        s = slots[r.plan.id]
        if any(getattr(r.plan, k) != s[k] for k in ("split", "category", "turns", "history_skill")):
            raise ValueError("Pilot category/turn quota changed")
        if recipe.input_policy and any(getattr(r.plan, k) != s[k] for k in (
                "input_policy", "student_system_mode", "identity_focus")):
            raise ValueError("Student input/identity focus quota changed")
        if recipe.character_id and any(getattr(r.plan, k) != s[k] for k in ("character_id", "boundary_focus")):
            raise ValueError("Character identity/boundary quota changed")
        if r.plan.run_fingerprint != binding["id"]:
            raise ValueError("Mixed generation runs cannot be published")
    source_reuse = validate_source_reuse(recipe, logical)
    if set(SKILLS) - {r.plan.history_skill for r in logical}:
        raise ValueError("Required conversation changes are missing")
    for split in recipe.targets:
        items = [r for r in logical if r.plan.split == split and set(r.plan.evidence_ids) & natural.keys()]
        if len(items) < recipe.pilot.natural_dialogues.get(split, 0) or sum(
            r.plan.category == "alignment" for r in items) < recipe.pilot.natural_alignment.get(split, 0):
            raise ValueError("Too few scenarios use newly confirmed natural interactions")
    reserved = reservations(store, recipe)
    for r in [*logical, *records]:
        if set(r.plan.evidence_ids) & set(reserved["evidence_ids"]) or set(r.plan.group_ids) & set(reserved["groups"]):
            raise ValueError("Frozen evaluation evidence leaked into generation")
        audit = store.get("turn_review", r.id)
        raw = r.model_copy(update={"reviews": r.reviews[:-1]})
        if audit["record_sha256"] != digest(raw.model_dump(mode="json")):
            raise ValueError("Turn review belongs to changed content")
        if [t["assistant_index"] for t in audit["turns"]] != list(range(r.plan.turns)):
            raise ValueError("Missing per-turn review")
        for i in r.supervised_assistant_indices:
            turn = audit["turns"][i]
            if not all(turn[k] for k in ("factual_support", "reaction_fit", "body_style", "continuity",
                                        "customization", "chinese_naturalness", "responsive", "memory_consistency")):
                raise ValueError("A supervised turn failed review")
    if not lengths or any(n > recipe.cutoff_len for n in lengths.values()):
        raise ValueError("Actual Factory lengths are missing or exceed cutoff")
    supervision = supervision_statistics(records)
    for split in recipe.targets:
        if not supervision["by_split"].get(split, {}).get("exported_turn_buckets", {}).get("7-12"):
            raise ValueError("Segmentation removed all long training sequences from " + split)
    inputs = {split: {
        "logical_modes": dict(Counter(r.plan.student_system_mode for r in logical if r.plan.split == split)),
        "logical_identity_focus": dict(Counter(r.plan.identity_focus or "ordinary" for r in logical
                                               if r.plan.split == split)),
        "exported_modes": dict(Counter(r.plan.student_system_mode for r in records if r.plan.split == split)),
    } for split in recipe.targets} if recipe.input_policy else None
    return {"source_prerequisites": report, **source_reuse,
            **({"student_inputs_by_split": inputs} if inputs else {}),
            "logical_dialogues": len(logical), "run_fingerprint": binding["id"],
            "status": "awaiting_agent_calibration" if recipe.production and recipe.production.reviewer == "agent"
                      else "awaiting_human_calibration"}
