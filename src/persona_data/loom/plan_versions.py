"""Reuse unchanged, independently reviewed scenarios after a generation-only fix."""
from ..models import digest
from .contracts import PersonaSpec, ScenarioPlan
from .pilot import quota_slots, run_binding
from .planning import Planned
from .store import write_json, write_rows


def reuse_plans(store, source_recipe, recipe, teacher, persona_id):
    if not source_recipe.pilot or not recipe.pilot or source_recipe.id == recipe.id:
        raise ValueError("Reuse requires two distinct pilot versions")
    if source_recipe.model_dump(exclude={"id"}) != recipe.model_dump(exclude={"id"}):
        raise ValueError("Cannot reuse scenarios after changing recipe constraints")
    original = store.get("run_binding", source_recipe.id)
    if original["recipe"] != source_recipe.model_dump(mode="json"):
        raise ValueError("Source recipe differs from its frozen run binding")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    binding = run_binding(store, recipe, persona, teacher)
    unchanged = set(original) - {"id", "recipe", "engine"}
    if unchanged != set(binding) - {"id", "recipe", "engine"} or any(original[k] != binding[k] for k in unchanged):
        raise ValueError("Planning inputs changed; replan instead of reusing")
    if set(original["engine"]) != set(binding["engine"]):
        raise ValueError("Planning engine boundary changed; replan")
    changed = {k for k in original["engine"] if original["engine"][k] != binding["engine"][k]}
    if changed != {"generation.py"}:
        raise ValueError("Only a generation-only change permits reviewed scenario reuse")
    slots = {s["id"]: s for s in quota_slots(source_recipe)}
    targets = {s["id"]: s for s in quota_slots(recipe)}
    fits = store.objects("plan_fit")
    staged = []
    for raw in store.objects("plan"):
        if raw["id"] not in slots:
            continue
        old = ScenarioPlan.model_validate(raw)
        if old.run_fingerprint != original["id"] or any(
            getattr(old, k) != slots[old.id][k] for k in ("split", "category", "turns", "family", "history_skill")
        ):
            raise ValueError("Source scenario differs from its frozen slot")
        provenance = store.get("plan_provenance", old.id)
        result = store.get("teacher_call", provenance["call_id"])["result"]
        candidate = next((p for p in result["plans"] if p["slot_id"] == old.id), None) if "plans" in result else result
        p = Planned.model_validate(candidate)
        content = p.model_dump(mode="json", exclude={"slot_id", "fact_ids", "evidence_fit"})
        if p.slot_id != old.id or any(raw[k] != v for k, v in content.items()):
            raise ValueError("Source plan content differs from its teacher provenance")
        approved = [a for a in fits if a["slot_id"] == old.id
                    and a["plan_sha256"] == digest(p.model_dump(mode="json"))
                    and all(a.get(k) for k in ("evidence_fit", "distinct_situation", "user_role_integrity",
                                              "category_fit", "history_skill_fit"))]
        if not approved:
            raise ValueError("Source scenario lacks a bound independent plan review")
        review = approved[-1]
        expected_refs = [store.get("interaction", i)["evidence_id"] for i in old.interaction_ids]
        expected_refs += [review["fact_selection"][i] for i in p.fact_ids]
        if old.evidence_ids != list(dict.fromkeys(expected_refs)):
            raise ValueError("Source plan evidence differs from its reviewed selections")
        target_id = recipe.id + old.id[len(source_recipe.id):]
        if target_id not in targets:
            raise ValueError("Source scenario has no corresponding target slot")
        new = old.model_copy(update={"id": target_id, "run_fingerprint": binding["id"]})
        if any(getattr(new, k) != targets[target_id][k] for k in ("split", "category", "turns", "family", "history_skill")):
            raise ValueError("Target slot differs from the unchanged scenario")
        receipt = {"recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_plan_id": old.id,
                   "plan_id": new.id, "source_plan_sha256": digest(old.model_dump(mode="json")),
                   "plan_sha256": digest(new.model_dump(mode="json")), "source_run_fingerprint": original["id"],
                   "run_fingerprint": binding["id"], "source_review": review,
                   "scope": "unchanged_scenario_only; no dialogue or dialogue-review reuse",
                   "changed_engine_files": sorted(changed)}
        staged.append((new, receipt, {**provenance, "run_fingerprint": binding["id"],
                                     "source_plan_id": old.id, "reuse_receipt_sha256": digest(receipt)}))
    for plan, receipt, provenance in staged:
        store.put("plan", plan.id, plan)
        store.put("plan_reuse", plan.id, receipt)
        store.put("plan_provenance", plan.id, provenance)
    ordered = {s["id"]: i for i, s in enumerate(quota_slots(recipe))}
    plans = [p for p in store.objects("plan") if p["id"] in ordered]
    plans.sort(key=lambda p: ordered[p["id"]])
    write_rows(store.root / (recipe.id + "-plans.jsonl"), plans)
    report = {"recipe_id": recipe.id, "reused_plans": len(staged), "planned": len(plans),
              "generated_dialogues_reused": 0, "run_fingerprint": binding["id"],
              "complete": len(plans) == len(targets), "targets": recipe.targets, "gaps": []}
    write_json(store.root / (recipe.id + "-plan-report.json"), report)
    return report
