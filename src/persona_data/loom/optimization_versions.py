"""Reuse verified scenarios in an independent optimization experiment.

This does not relabel or accept old generated conversations. Their original
workspace, identities, reviews and model calls remain the comparison baseline.
"""
from pathlib import Path

from ..models import digest
from .contracts import BehaviorPack, PersonaSpec, ScenarioPlan
from .data_versions import _source_plan
from .pilot import quota_slots, run_binding
from .store import file_hash, write_json, write_rows


def fork_scenarios(store, source_recipe, recipe, teacher, persona_id, *, user_style=False):
    if (not source_recipe.pilot or not recipe.pilot or not recipe.optimization
            or source_recipe.id == recipe.id):
        raise ValueError("Optimization experiments require distinct versioned pilot recipes")
    excluded = {"id", "optimization"} | ({"behavior_id"} if user_style else set())
    if source_recipe.model_dump(exclude=excluded) != recipe.model_dump(exclude=excluded):
        raise ValueError("Optimization experiments cannot change dataset constraints")
    target_pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    if user_style:
        source_pack = BehaviorPack.model_validate(store.get("behavior", source_recipe.behavior_id))
        if (source_pack.id == target_pack.id or target_pack.user_style is None
                or source_pack.model_dump(exclude={"id", "user_style"})
                != target_pack.model_dump(exclude={"id", "user_style"})):
            raise ValueError("User style fork may change only the version and soft user style profile")
    source = store.get("run_binding", source_recipe.id)
    if source["recipe"] != source_recipe.model_dump(mode="json"):
        raise ValueError("Source recipe changed after planning")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    target = run_binding(store, recipe, persona, teacher)
    changed = {"id", "recipe", "engine"} | ({"behavior_sha256"} if user_style else set())
    unchanged = set(source) - changed
    if (unchanged != set(target) - changed
            or any(source[k] != target[k] for k in unchanged)):
        raise ValueError("Evidence, teacher, persona or evaluation reservation changed; replan")
    # Generation/execution may change, but the planner and input renderer may not.
    for name in ("planning.py", "context.py"):
        if source["engine"][name] != target["engine"][name]:
            raise ValueError("Planning or context semantics changed; replan")
    old_slots = {s["id"]: s for s in quota_slots(source_recipe)}
    new_slots = {s["id"]: s for s in quota_slots(recipe)}
    staged = []
    for old in store.objects("plan"):
        if old["id"] not in old_slots:
            continue
        fields = ("split", "category", "turns", "family", "history_skill")
        if (old["run_fingerprint"] != source["id"] or old["behavior_id"] != source_recipe.behavior_id
                or old["behavior_sha256"] != source["behavior_sha256"]
                or any(old[k] != old_slots[old["id"]][k] for k in fields)):
            raise ValueError("Source scenario differs from its run or quota")
        base, review, chain = _source_plan(store, old)
        new_id = recipe.id + old["id"][len(source_recipe.id):]
        new = ScenarioPlan.model_validate({**old, "id": new_id, "run_fingerprint": target["id"],
            "behavior_id": target_pack.id, "behavior_sha256": target_pack.fingerprint})
        if new_id not in new_slots or any(getattr(new, k) != new_slots[new_id][k] for k in fields):
            raise ValueError("Target quota differs from its source scenario")
        receipt = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_plan_id": old["id"],
                   "plan_id": new_id, "source_plan_sha256": digest(old), "plan_sha256": digest(new.model_dump(mode="json")),
                   "source_run_fingerprint": source["id"], "run_fingerprint": target["id"],
                   "source_review": review, "source_reuse_chain": chain, "base_plan": base,
                   "scope": ("unchanged_reviewed_scenario_with_new_soft_user_style; no dialogue or dialogue-review reuse"
                             if user_style else "unchanged_reviewed_scenario; no dialogue or dialogue-review reuse"),
                   "migration_engine_sha256": file_hash(Path(__file__))}
        staged.append((new, receipt))
    # Validate the entire selection before accepting any scenario.
    for plan, receipt in staged:
        store.put("plan", plan.id, plan)
        store.put("plan_reuse", plan.id, receipt)
        store.put("plan_provenance", plan.id, {
            **store.get("plan_provenance", receipt["source_plan_id"]),
            "source_plan_id": receipt["source_plan_id"], "run_fingerprint": target["id"],
            "reuse_receipt_sha256": digest(receipt)})
    order = {s["id"]: i for i, s in enumerate(quota_slots(recipe))}
    plans = sorted([p.model_dump(mode="json") for p, _ in staged], key=lambda p: order[p["id"]])
    write_rows(store.root / (recipe.id + "-plans.jsonl"), plans)
    report = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "reused_plans": len(plans),
              "generated_dialogues_reused": 0, "reviewed_dialogues_reused": 0, "run_fingerprint": target["id"],
              "complete": len(plans) == len(new_slots), "targets": recipe.targets,
              **({"user_style_profile_id": target_pack.user_style.id} if user_style else {})}
    store.put("optimization_fork", recipe.id, report)
    write_json(store.root / (recipe.id + "-optimization-fork.json"), report)
    return report
