"""Immutable per-turn checkpoints and causal suffix repair decisions."""
from copy import deepcopy

from ..models import digest
from .contracts import DialogueRecord

TURN_KEYS = ("factual_support", "reaction_fit", "body_style", "continuity", "customization",
             "chinese_naturalness", "responsive", "memory_consistency")


class EarlyCheckError(ValueError):
    def __init__(self, turn, errors):
        self.turn, self.errors = turn, errors
        super().__init__(f"turn:{turn}:early_check:" + ";".join(errors))


def record_id(plan, attempt):
    return plan.id + (":run:" + plan.run_fingerprint[:16] if plan.run_fingerprint else "") + f":attempt:{attempt}"


def save_checkpoint(store, plan, persona_sha, attempt, *, messages, annotations, call_ids,
                    translation_ids, expression_actions, styles, turn_calls, lineage=None):
    value = {"record_id": record_id(plan, attempt), "plan_id": plan.id, "attempt": attempt,
             "run_fingerprint": plan.run_fingerprint, "plan_sha256": digest(plan.model_dump(mode="json")),
             "persona_sha256": persona_sha, "messages": [m.model_dump() for m in messages],
             "annotations": [a.model_dump() for a in annotations], "generation_call_ids": list(call_ids),
             "translation_ids": list(translation_ids), "expression_actions": list(expression_actions),
             "styles": deepcopy(styles), "turn_calls": deepcopy(turn_calls), "lineage": lineage or [],
             "completed_assistant_turns": len(annotations)}
    value["id"] = value["record_id"] + f":prefix:{len(annotations)}"
    value["state_sha256"] = digest(value)
    store.put("dialogue_checkpoint", value["id"], value)
    return value


def latest_checkpoint(store, plan, persona_sha, attempt):
    candidates = [c for c in store.objects("dialogue_checkpoint") if c["record_id"] == record_id(plan, attempt)]
    if not candidates:
        return None
    value = max(candidates, key=lambda c: c["completed_assistant_turns"])
    if (value["state_sha256"] != digest({k: v for k, v in value.items() if k != "state_sha256"})
            or value["plan_sha256"] != digest(plan.model_dump(mode="json"))
            or value["persona_sha256"] != persona_sha or value["run_fingerprint"] != plan.run_fingerprint):
        raise ValueError("Checkpoint provenance changed")
    n = value["completed_assistant_turns"]
    from .context import student_prefix
    prefix = [m.model_dump() for m in student_prefix(plan)]
    offset = len(prefix)
    if (not 0 < n <= plan.turns or len(value["messages"]) != offset + 2 * n
            or len(value["annotations"]) != n or len(value["turn_calls"]) != n
            or [a["assistant_index"] for a in value["annotations"]] != list(range(n))
            or value["messages"][:offset] != prefix
            or [m["role"] for m in value["messages"]] != ["system"] * offset + ["user", "assistant"] * n):
        raise ValueError("Invalid causal checkpoint")
    for style in value["styles"]:
        evidence = store.get("evidence", style["evidence_id"])
        if (style["source_quote"] != evidence["quote"] or style["source_sha256"] != evidence["source_sha256"]
                or style["call_id"] not in value["generation_call_ids"]):
            raise ValueError("Checkpoint actor evidence changed")
    return deepcopy(value)


def choose_suffix(store, plan, persona_sha, attempt):
    """Keep the failed turn's user, but discard every later user and assistant."""
    if not attempt:
        return None
    previous = [o for o in store.objects("attempt_outcome") if o["plan_id"] == plan.id
                and o["run_fingerprint"] == plan.run_fingerprint and o["attempt"] == attempt - 1
                and o["status"] == "rejected"]
    if not previous:
        return None
    outcome = previous[0]
    state = latest_checkpoint(store, plan, persona_sha, attempt - 1)
    if state is None:
        return None
    source_id = record_id(plan, attempt - 1)
    audits = [a for a in store.objects("turn_review") if a.get("record_id") == source_id]
    # turn_review keys are record IDs, while older payloads omit record_id.
    try:
        from .review_feedback import effective_turn_review
        audit = effective_turn_review(store, source_id)
    except ValueError:
        audit = audits[0] if audits else None
    first, dimensions, prefix_basis = None, [], "deterministic_only_candidate"
    if audit:
        raw = store.get("generated", source_id)
        if (digest(raw) != audit["record_sha256"]
                or [v["assistant_index"] for v in audit["turns"]] != list(range(plan.turns))
                or raw["messages"] != state["messages"] or raw["annotations"] != state["annotations"]
                or raw["generation_call_ids"] != state["generation_call_ids"]):
            raise ValueError("Suffix source differs from its bound review")
        bad = [v for v in audit["turns"] if not all(v[k] for k in TURN_KEYS)]
        provenance = store.get("review_provenance", source_id)
        # A global/length/segmentation problem cannot be assigned to a safe suffix.
        if provenance["deterministic_errors"] or not bad:
            return None
        first = bad[0]["assistant_index"]
        dimensions = [k for k in TURN_KEYS if not bad[0][k]]
        prefix_basis = "all_review_dimensions_passed"
    elif "first_failed_assistant_index" in outcome:
        first = outcome["first_failed_assistant_index"]
        dimensions = ["customization"]
    if first is None or not 0 <= first < state["completed_assistant_turns"]:
        return None
    # Repair at zero is a full rewrite with causal feedback, not a saved prefix.
    prefix = deepcopy(state)
    offset = int(prefix["messages"][0]["role"] == "system")
    pending_user = prefix["messages"][offset + 2 * first]
    failed_reply = prefix["messages"][offset + 1 + 2 * first]["content"]
    pending_user_call = prefix["turn_calls"][first]["user"]
    prefix["messages"] = prefix["messages"][:offset + 2 * first]
    prefix["annotations"] = prefix["annotations"][:first]
    prefix["styles"] = prefix["styles"][:first]
    prefix["expression_actions"] = prefix["expression_actions"][:first]
    prefix["turn_calls"] = prefix["turn_calls"][:first]
    translations = [store.get("translation", key)["call_id"] for key in prefix["translation_ids"]]
    prefix["generation_call_ids"] = translations + [
        call for turn in prefix["turn_calls"] for call in (turn["user"], turn["assistant"]) if call]
    proof = {"source_record_id": source_id, "source_checkpoint_id": state["id"],
             "source_checkpoint_sha256": state["state_sha256"], "target_record_id": record_id(plan, attempt),
             "first_failed_assistant_index": first, "preserved_assistant_turns": first,
             "prefix_sha256": digest(prefix["messages"]), "pending_user": pending_user,
             "pending_user_call_id": pending_user_call, "prefix_basis": prefix_basis,
             "full_dialogue_review_required": True, "failed_dimensions": dimensions,
             "rejected_reply_at_repair_point": failed_reply}
    if audit and audit.get("secondary_review_sources"):
        proof["secondary_review_sources"] = audit["secondary_review_sources"]
    from .character import mixed_address_errors
    local = mixed_address_errors(failed_reply)
    if local:
        proof["local_reply_errors"] = local
    store.put("suffix_repair", proof["target_record_id"], proof)
    prefix.update(completed_assistant_turns=first, pending_user=pending_user,
                  pending_user_call_id=pending_user_call, repair_proof=proof)
    return prefix


def check_partial(store, plan, persona_sha, messages, annotations, pack):
    from .generation import deterministic_checks
    partial = DialogueRecord(id="partial-check", plan=plan.model_copy(update={"turns": len(annotations)}),
                             messages=messages, annotations=annotations,
                             supervised_assistant_indices=list(range(len(annotations))),
                             persona_sha256=persona_sha, generation_call_ids=[], lineage=[])
    errors = deterministic_checks(partial, pack, store, complete=False)
    if errors:
        first = min(int(e.split(":")[1]) for e in errors if e.startswith("turn:")) if all(
            e.startswith("turn:") for e in errors) else 0
        raise EarlyCheckError(first, errors)


def causal_feedback(feedback, turn, repair_proof=None):
    """Never leak an abandoned future user's private details through reviewer prose."""
    result = []
    for item in feedback:
        failed = [{"assistant_index": f["assistant_index"], "failed_dimensions": f["failed_dimensions"]}
                  for f in item.get("failed_turns", []) if f["assistant_index"] <= turn]
        codes = [r for r in item.get("reasons", []) if r == "overlength_retry_more_concise"]
        if failed or codes:
            result.append({"attempt": item["attempt"], "failed_turns": failed, "reasons": codes})
        # Whole-dialogue style failure can coexist with successful turn checks.
        # Only carry the category, never abandoned future dialogue or reviewer prose.
        if item.get("voice_failure") in {"generic", "caricature", "relationship_mismatch"}:
            result.append({"attempt": item["attempt"], "voice_failure": item["voice_failure"]})
    if repair_proof and turn == repair_proof["first_failed_assistant_index"]:
        result.append({"repair_this_reply": True, "failed_dimensions": repair_proof["failed_dimensions"],
                       "rejected_reply": repair_proof["rejected_reply_at_repair_point"],
                       "instruction": "这是一条未通过的旧候选，不是对话历史；根据实际用户消息和原证据重写。",
                       **({"local_reply_errors": repair_proof["local_reply_errors"]}
                          if repair_proof.get("local_reply_errors") else {}),
                       **({"fact_repair_checks": [
                           "逐个检查当前回复的断言及其适用对象；原作事实真实，不等于它属于用户当前描述的那次事件。",
                           "只有实际用户历史明确建立对应关系，才能补写具体来源、人物、原因或结果；否则保留条件、说明只是记得的旧事，或先询问。"
                       ]} if "factual_support" in repair_proof["failed_dimensions"] else {})})
    return result
