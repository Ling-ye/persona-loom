"""Versioned execution of pilot slots; workers share a single writer/encoder."""
import subprocess

from pydantic import ValidationError

from ..models import AdapterError, digest
from .character import reviewable_plans
from .contracts import DialogueRecord, Memory, PersonaSpec, ScenarioPlan
from .execution import run_workers
from .store import write_rows
from .suffix_repair import EarlyCheckError


def generate_slot(store, teacher, recipe, persona, binding, plan, counter):
    from .generation import generate_dialogue, review_dialogue
    from .segmentation import segment

    done = {r["id"] for r in store.objects("attempt_outcome")}
    for attempt in range(recipe.max_attempts_per_slot):
        teacher.runtime.check()
        attempt_id = digest([binding["id"], plan.id, attempt])
        if attempt_id in done:
            continue
        result = None
        for retry in range(recipe.pilot.technical_retries + 1):
            teacher.runtime.check()
            try:
                raw = store.stage("dialogue", {"run": binding["id"], "plan": plan.model_dump(mode="json"),
                                              "attempt": attempt},
                                  lambda: generate_dialogue(store, teacher, plan, persona, attempt))
                record = DialogueRecord.model_validate(raw)
                length = counter([m.model_dump() for m in record.messages])
                if length > recipe.cutoff_len and (recipe.character_id or attempt + 1 < recipe.max_attempts_per_slot):
                    result = {"status": "rejected", "reasons": ["overlength_retry_more_concise"], "tokens": length}
                else:
                    reviewed = DialogueRecord.model_validate(store.stage(
                        "review", {"run": binding["id"], "record": raw},
                        lambda: review_dialogue(store, teacher, record)))
                    if not reviewed.reviews[-1].accepted:
                        result = {"status": "rejected", "reasons": reviewed.reviews[-1].reasons, "tokens": length}
                    else:
                        if recipe.production:
                            from .character_authorization import authorization_at
                            from .character_data_review import audit_record
                            authorizations = [a for a in store.objects("character_authorization")
                                              if a["recipe_sha256"] == digest(recipe.model_dump(mode="json"))]
                            if len(authorizations) != 1:
                                raise ValueError("Production candidate requires one bound data authorization")
                            authorization_id = "character-authorization-" + digest(authorizations[0])
                            authorization_at(store, recipe, authorization_id, "data_admission")
                            admission = audit_record(store, teacher, recipe, reviewed.model_dump(mode="json"), authorization_id)
                            if not admission["accepted"]:
                                result = {"status": "rejected", "record_id": reviewed.id,
                                          "reasons": ["delegated_admission:" + admission["reason"]], "tokens": length}
                                break
                        parts = []
                        if length > recipe.cutoff_len:
                            def memories(prefix):
                                return [Memory(id="prior-" + str(i), text=p["role"] + "：" + p["content"]).model_dump()
                                        for i, p in list(enumerate(prefix))[-4:]]
                            for part in segment(reviewed, counter, recipe.cutoff_len, memories):
                                parts.append(DialogueRecord.model_validate(store.stage(
                                    "segment_review", {"run": binding["id"], "record": part.model_dump(mode="json")},
                                    lambda part=part: review_dialogue(store, teacher, part))))
                        if parts and not all(p.reviews[-1].accepted for p in parts):
                            result = {"status": "rejected", "reasons": ["causal_segment_review_failed"], "tokens": length}
                        else:
                            if parts:
                                store.put("accepted_segments", plan.id,
                                          {"plan_id": plan.id, "record_ids": [p.id for p in parts]})
                            store.put("accepted", plan.id, reviewed)
                            result = {"status": "accepted", "record_id": reviewed.id,
                                      "segment_ids": [p.id for p in parts], "tokens": length}
                break
            except (AdapterError, OSError, subprocess.SubprocessError, ValidationError) as exc:
                teacher.runtime.technical_failure(exc)
                store.append_event("technical_failure", {
                    "recipe_id": recipe.id, "run_fingerprint": binding["id"], "plan_id": plan.id,
                    "attempt": attempt, "retry": retry, "error_type": type(exc).__name__, "reason": str(exc)[:2000]})
                # RequestGate applies the shared transport circuit. No quality attempt is spent.
            except ValueError as exc:
                if any(marker in str(exc) for marker in ("Immutable object changed", "Checkpoint provenance",
                                                         "Checkpoint actor", "Suffix source", "Invalid causal checkpoint")):
                    raise
                result = {"status": "rejected", "reasons": ["invalid_candidate_or_review:" + str(exc)]}
                if isinstance(exc, EarlyCheckError):
                    result["first_failed_assistant_index"] = exc.turn
                break
        if result is None:
            return {"status": "technical_incomplete"}
        outcome = {"id": attempt_id, "recipe_id": recipe.id, "plan_id": plan.id,
                   "run_fingerprint": binding["id"], "attempt": attempt, **result}
        store.put("attempt_outcome", attempt_id, outcome)
        if result["status"] == "accepted":
            return {"status": "accepted", "record_id": result["record_id"]}
    return {"status": "semantic_exhausted"}


def generate_optimized(store, teacher, recipe, persona_id, max_new, plan_id, counter, *,
                       concurrency=2, max_inflight=None, resume=False):
    from .pilot import preflight, progress, quota_slots, run_binding

    if max_new is not None and max_new < 1:
        raise ValueError("max-new must be positive")
    if counter is None:
        raise ValueError("Pilot generation requires the actual Factory encoder")
    if recipe.production and (concurrency > 3 or (max_inflight is not None and max_inflight > 3)):
        raise ValueError("Character production teacher concurrency must not exceed three")
    if not preflight(store, recipe)["ready"]:
        raise ValueError("Confirmed natural interaction quota has not been met")
    teacher.optimization = recipe.optimization
    teacher.prompt_profile = recipe.optimization.prompt_profile
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    binding = run_binding(store, recipe, persona, teacher)
    order = {s["id"]: i for i, s in enumerate(quota_slots(recipe))}
    plans = sorted([ScenarioPlan.model_validate(p) for p in store.objects("plan") if p["id"] in order],
                   key=lambda p: order[p.id])
    if any(p.run_fingerprint != binding["id"] for p in plans):
        raise ValueError("Plans belong to another run; create a new recipe version")
    if plan_id:
        plans = [p for p in plans if p.id == plan_id]
        if not plans:
            raise ValueError("Unknown plan ID")
    accepted = {r["plan"]["id"] for r in store.objects("accepted")}
    plans = reviewable_plans(store, recipe, plans)
    done = {r["id"] for r in store.objects("attempt_outcome")}
    pending = [p for p in plans if p.id not in accepted and not all(
        digest([binding["id"], p.id, a]) in done for a in range(recipe.max_attempts_per_slot))]
    pending = pending[:max_new] if max_new is not None else pending

    def export():
        snapshot = progress(store, recipe)
        write_rows(store.root / (recipe.id + "-accepted.jsonl"),
                   [r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")])
        write_rows(store.root / (recipe.id + "-rejections.jsonl"),
                   [r for r in store.objects("attempt_outcome") if r["recipe_id"] == recipe.id and r["status"] == "rejected"])
        print(f"loom pilot: {snapshot['accepted']}/{sum(recipe.targets.values())} accepted", flush=True)

    execution = run_workers(store, teacher, recipe, pending, counter,
                            lambda s, t, p, c: generate_slot(s, t, recipe, persona, binding, p, c),
                            concurrency=concurrency, max_inflight=max_inflight, resume=resume, on_completed=export)
    export()
    return {**progress(store, recipe), "processed_this_call": execution["processed_slots"],
            "technical_circuit_open": execution["technical_circuit_open"], "paused": execution["paused"],
            "run_fingerprint": binding["id"], "execution_id": execution["id"]}
