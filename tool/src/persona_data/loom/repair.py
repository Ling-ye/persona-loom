"""Return actual model failures to training without reusing independent tests."""
from pathlib import Path

from .contracts import DialogueRecord, Transform
from .generation import review_dialogue
from .store import factory_digest, read_rows


def import_repair(store, teacher, record_path, actual_responses, response_id):
    record = DialogueRecord.model_validate_json(Path(record_path).read_text(encoding="utf-8"))
    rows = read_rows(actual_responses)
    matches = [r for r in rows if r.get("response_id", r.get("row_sha256")) == response_id]
    if len(matches) != 1:
        raise ValueError("Repair must refer to one actual model response")
    response = matches[0]
    if "row_sha256" in response and response["row_sha256"] != factory_digest(
            {k: v for k, v in response.items() if k != "row_sha256"}):
        raise ValueError("Original response checksum mismatch")
    history = response.get("messages", response.get("prompt"))
    body = [m.model_dump() for m in record.messages if m.role != "system"]
    original_body = [m for m in history if m["role"] != "system"]
    if record.plan.input_policy:
        from .context import assert_student_messages
        assert_student_messages(record.plan, record.messages)
        actual_system = response.get("agent_system", response.get("system"))
        if actual_system is None:
            actual_system = next((m["content"] for m in history if m["role"] == "system"), "")
        target_system = next((m.content for m in record.messages if m.role == "system"), "")
        if actual_system != target_system or response.get("template_default_system"):
            raise ValueError("No-identity failure repair must preserve the actual student input")
    if body[:-1] != original_body or record.messages[-1].content == response["text"]:
        raise ValueError("Repair must keep the actual failed prefix and change only its target")
    if record.supervised_assistant_indices != [record.plan.turns - 1]:
        raise ValueError("A failure repair may supervise only the repaired final assistant turn")
    case_id = response.get("case_id")
    if case_id and case_id not in record.failure_case_ids:
        raise ValueError("Repair lost its evaluation-case provenance")
    for case in record.failure_case_ids:
        store.consume_evaluation(case, "sft_repair_attempt:" + record.id)
    record.lineage.append(Transform(operation="repair", parent_ids=[response_id], actor="actual-model-failure"))
    record.reviews = []
    reviewed = review_dialogue(store, teacher, record)
    store.put("repair", reviewed.id, reviewed)
    if reviewed.reviews[-1].accepted:
        store.put("accepted", reviewed.plan.id, reviewed)
    return {"record_id": reviewed.id, "accepted": reviewed.reviews[-1].accepted,
            "retired_cases": reviewed.failure_case_ids}
