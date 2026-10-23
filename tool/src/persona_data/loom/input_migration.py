"""Create unapproved student projections of old data; never inherit old reviews."""
from pathlib import Path

from ..models import digest
from .context import student_prefix
from .contracts import AgentContext, DialogueRecord, Transform
from .release import verify_release
from .store import file_hash, read_rows, write_json, write_rows


def source_plan_root(store, plan_id):
    parents = {r["plan_id"]: r["source_plan_id"] for kind in ("plan_reuse", "plan_revision")
               for r in store.objects(kind) if r.get("plan_id") and r.get("source_plan_id")}
    visited = set()
    while plan_id in parents:
        if plan_id in visited:
            raise ValueError("Cyclic scenario lineage")
        visited.add(plan_id)
        plan_id = parents[plan_id]
    return plan_id


def project_record(record, *, mode=None):
    """Project a complete conversation, keeping all causally needed context.

    Dropping nonempty context is a regeneration task, never an automatic edit.
    Returned records are candidates for fresh planning/review, not publishable data.
    """
    mode = mode or ("empty" if record.plan.context == AgentContext() else "context_only")
    if mode == "empty" and record.plan.context != AgentContext():
        raise ValueError("Cannot drop potentially required context; regenerate an independent empty-input scenario")
    key = "student-projection:" + digest([record.model_dump(mode="json"), mode])[:24]
    plan = record.plan.model_copy(update={"id": key, "input_policy": "no_identity_v1",
                                          "student_system_mode": mode, "identity_focus": None,
                                          "run_fingerprint": None})
    plan = type(plan).model_validate(plan.model_dump(mode="json"))
    return DialogueRecord.model_validate({**record.model_dump(mode="json"), "id": key, "plan": plan.model_dump(),
        "messages": [m.model_dump() for m in student_prefix(plan) + [m for m in record.messages if m.role != "system"]],
        "conversation_id": record.conversation_id or record.plan.id, "reviews": [],
        "lineage": [t.model_dump() for t in record.lineage] + [Transform(
            operation="rewrite", parent_ids=[record.id], actor="student_input_projection_requires_fresh_review",
            prompt_hash=digest(["no_identity_v1", mode])).model_dump()]})


def prepare_candidates(store, releases, output):
    """Sources are priority-ordered (R15 before R14); deduplicate ancestral plans."""
    output = Path(output)
    if output.exists():
        raise ValueError("Input migration is immutable; choose a new directory")
    candidates, seen, decisions = [], set(), []
    sources = {}
    for release in map(Path, releases):
        verify_release(release)
        sources[str(release.resolve())] = file_hash(release / "manifest.json")
        source = release / "conversations.jsonl"
        for raw in read_rows(source if source.exists() else release / "dialogues.jsonl"):
            record = DialogueRecord.model_validate(raw)
            root = source_plan_root(store, record.conversation_id or record.plan.id)
            if root in seen:
                decisions.append({"source_id": record.id, "source_plan_root": root, "status": "duplicate_ancestor"})
                continue
            seen.add(root)
            projected = project_record(record)
            candidates.append(projected)
            decisions.append({"source_id": record.id, "source_plan_root": root, "candidate_id": projected.id,
                              "status": "requires_new_slot_plan_and_full_turn_review"})
    from .pilot_diagnostic import artifact_stage
    with artifact_stage(output) as stage:
        write_rows(stage / "candidates.jsonl", candidates)
        write_rows(stage / "lineage-decisions.jsonl", decisions)
        write_json(stage / "manifest.json", {"kind": "student_input_candidates_v1", "sources": sources,
            "candidates": len(candidates), "accepted": 0,
            "next": "Plan under the new recipe and independently review student-visible messages; never carry cached approval.",
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "candidates": len(candidates), "accepted": 0,
            "duplicate_ancestors": len(decisions) - len(candidates)}
