"""Carry unchanged outputs only when their exact reviewer request is cached.

Replaying the existing independent judgement is explicit; this never performs a
new teacher request and never calls an earlier judgement a new opinion.
"""
from pathlib import Path

from ..models import AdapterError, digest
from .context import student_prefix
from .contracts import BehaviorPack, DialogueRecord, PersonaSpec, Transform
from .data_versions import _optional, _source_dialogue, _source_plan
from .generation import review_dialogue
from .pilot import quota_slots, run_binding
from .store import file_hash, write_json
from .teacher import Teacher


class ReviewCacheMiss(ValueError):
    pass


class CacheOnlyBackend:
    def generate(self, prompt, schema):
        raise ReviewCacheMiss("Exact reviewer request is not cached; explicit new review or regeneration required")


class CacheOnlyTeacher(Teacher):
    def __init__(self, store, identity):
        super().__init__(store, CacheOnlyBackend())
        self._identity = identity

    @property
    def identity(self):
        return self._identity


def carry_unchanged(store, source_recipe, recipe, teacher, persona_id):
    if (not source_recipe.pilot or not recipe.pilot or not recipe.optimization
            or source_recipe.id == recipe.id
            or source_recipe.model_dump(exclude={"id", "optimization"})
            != recipe.model_dump(exclude={"id", "optimization"})):
        raise ValueError("Carry requires unchanged pilot constraints and a separate optimization version")
    source = store.get("run_binding", source_recipe.id)
    if source["recipe"] != source_recipe.model_dump(mode="json"):
        raise ValueError("Source recipe changed")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    target = run_binding(store, recipe, persona, teacher)
    unchanged = set(source) - {"id", "recipe", "engine"}
    if (unchanged != set(target) - {"id", "recipe", "engine"}
            or any(source[k] != target[k] for k in unchanged)):
        raise ValueError("Cannot carry after changing persona, facts, rules, teacher or evaluation reservation")
    slots = {s["id"]: s for s in quota_slots(source_recipe)}
    plans = {p["id"]: p for p in store.objects("plan") if p["id"] in slots}
    targets = {}
    for old in plans.values():
        _source_plan(store, old)
        new = store.get("plan", recipe.id + old["id"][len(source_recipe.id):])
        if (old["run_fingerprint"] != source["id"] or new["run_fingerprint"] != target["id"]
                or {k: v for k, v in old.items() if k not in {"id", "run_fingerprint"}}
                != {k: v for k, v in new.items() if k not in {"id", "run_fingerprint"}}):
            raise ValueError("Carry requires an unchanged, verified target scenario")
        _source_plan(store, new)
        targets[old["id"]] = new
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    originals = [r for r in store.objects("accepted") if r["plan"]["id"] in plans]
    dialogues = [_source_dialogue(store, r, plans, source, pack) for r in originals]
    reuse_binding = {
        "recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_run_binding": source,
        "target_run_fingerprint": target["id"], "reuse_engine_sha256": file_hash(Path(__file__)),
        "source_plans_sha256": digest(plans), "source_records_sha256": digest(originals),
        "scope": "identical reviewer request replay; no new generation or judgement"}
    store.put("data_reuse_binding", recipe.id, reuse_binding)
    cached_teacher = CacheOnlyTeacher(store, teacher.identity)
    processed = 0
    for old, source_audit, styles in dialogues:
        target_plan = targets[old.plan.id]
        if _optional(store, "accepted", target_plan["id"]):
            continue  # Keep newly generated benchmark answers where already accepted.
        key = recipe.id + ":carry:" + digest([old.id, target["id"]])[:20]
        proof = {
            "recipe_id": recipe.id, "source_recipe_id": source_recipe.id, "source_record_id": old.id,
            "source_record_sha256": digest(old.model_dump(mode="json")), "target_record_id": key,
            "source_run_fingerprint": source["id"], "run_fingerprint": target["id"],
            "reuse_engine_sha256": reuse_binding["reuse_engine_sha256"],
            "scope": "verified metadata rebind; unchanged text, annotations and cached reviewer request",
            "new_teacher_judgement": False, "source_review_call_id": source_audit["call_id"]}
        candidate = DialogueRecord.model_validate({
            **old.model_dump(mode="json"), "id": key, "plan": target_plan, "reviews": [],
            **({"conversation_id": target_plan["id"]} if old.conversation_id else {}),
            "lineage": [*(t.model_dump() for t in old.lineage),
                        Transform(operation="rewrite", parent_ids=[old.id],
                                  actor="pipeline:metadata_rebind_cached_review",
                                  prompt_hash=digest(proof)).model_dump()]})
        if [m for m in candidate.messages if m.role == "system"] != student_prefix(candidate.plan):
            raise ValueError("Context rendering changed")
        source_call = store.get("teacher_call", source_audit["call_id"])
        cached_teacher.prompt_profile = source_call.get("prompt_profile", "legacy_v1")
        reviewed = None
        for retry in range(recipe.pilot.technical_retries + 1):
            try:
                reviewed = review_dialogue(store, cached_teacher, candidate)
                break
            except AdapterError as exc:
                # Replay any historically invalid protocol responses before the
                # cached valid response. No provider fallback exists here.
                if exc.code != "review_protocol" or retry == recipe.pilot.technical_retries:
                    raise
        audit = store.get("turn_review", key)
        if (audit["call_id"] != source_audit["call_id"] or audit["turns"] != source_audit["turns"]
                or not reviewed.reviews[-1].accepted
                or audit["record_sha256"] != digest(candidate.model_dump(mode="json"))
                or reviewed.messages != old.messages or reviewed.annotations != old.annotations):
            raise ValueError("Replayed judgement or its content differs; conversation not accepted")
        for style in styles:
            updated = {**style, "plan_id": candidate.plan.id, "run_fingerprint": target["id"],
                       "source_plan_id": old.plan.id, "source_run_fingerprint": source["id"],
                       "metadata_rebind_receipt": digest(proof)}
            store.put("actor_style", digest(updated), updated)
        store.put("dialogue_reuse", key, {
            **proof, "source_record": old.model_dump(mode="json"), "source_turn_review": source_audit,
            "candidate_sha256": digest(candidate.model_dump(mode="json")),
            "target_record_sha256": digest(reviewed.model_dump(mode="json")),
            "accepted": True, "human_review": False,
            "replayed_review": reviewed.reviews[-1].model_dump(mode="json"), "replayed_turn_review": audit})
        store.put("accepted", candidate.plan.id, reviewed)
        processed += 1
    receipts = [r for r in store.objects("dialogue_reuse") if r["recipe_id"] == recipe.id]
    result = {"recipe_id": recipe.id, "source_dialogues": len(dialogues),
              "carried_this_call": processed, "carried_dialogues": len(receipts),
              "new_generation_calls": 0, "new_judgements": 0, "human_calibrated": False,
              "run_fingerprint": target["id"]}
    write_json(store.root / (recipe.id + "-cached-carry.json"), result)
    return result
