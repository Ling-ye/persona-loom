"""Pilot checkpoint audits use synthetic fixtures, never real character source material."""
from pathlib import Path

import pytest
from test_loom_pipeline import record, setup

from persona_data.loom.audit import audit_pilot, teacher_statistics
from persona_data.loom.cli import recipe_at
from persona_data.loom.pilot import quota_slots
from persona_data.loom.store import Store
from persona_data.models import digest


def test_teacher_usage_deduplicates_partial_and_referenced_calls(tmp_path):
    with Store(tmp_path) as store:
        store.put("run_binding", "TEST", {"id": "TEST-fingerprint"})
        store.put("generated", "TEST:record", {"plan": {"id": "TEST:plan"}, "generation_call_ids": ["a", "a"]})
        store.put("actor_style", "style", {"plan_id": "TEST:plan", "call_id": "a"})
        store.put("teacher_call", "a", {"purpose": "character_turn", "elapsed_seconds": 3, "prompt": "TEST cached"})
        store.put("teacher_call", "b", {"purpose": "user_turn", "elapsed_seconds": 7, "prompt": "TEST-fingerprint"})
        store.put("teacher_call", "other", {"purpose": "user_turn", "elapsed_seconds": 50, "prompt": "other-run"})
        report = teacher_statistics(store, "TEST")
        assert report["unique_calls"] == 2 and report["recorded_seconds"] == 10
        assert report["prompt_bound_to_run_calls"] == 1
        assert report["by_purpose"]["character_turn"]["calls"] == 1
        assert "not batch_wall_time" in report["measure"]


def save_review(store, r):
    audit = {"record_sha256": digest(r.model_copy(update={"reviews": r.reviews[:-1]}).model_dump(mode="json")),
             "turns": [{"assistant_index": i, **dict.fromkeys(("factual_support", "reaction_fit", "body_style",
                 "continuity", "customization", "chinese_naturalness", "responsive", "memory_consistency"), True)}
                       for i in range(r.plan.turns)]}
    store.put("turn_review", r.id, audit)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    persona = setup(store)
    recipe = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r3.yaml")
    slot = quota_slots(recipe)[0]
    r = record(slot["turns"])
    r.id = slot["id"] + ":TEST"
    r.plan = r.plan.model_copy(update={k: v for k, v in slot.items() if k != "natural"})
    r.plan.run_fingerprint = "TEST-run"
    r.persona_sha256 = digest(persona.model_dump(mode="json"))
    store.put("run_binding", recipe.id, {"id": "TEST-run"})
    store.put("accepted", r.plan.id, r)
    save_review(store, r)

    def record_counts(python, model, records):
        strings = {s for item in records for m, a in zip(
            [m for m in item.messages if m.role == "assistant"], item.annotations, strict=True)
            for s in (a.lyric_text, m.content.replace(a.lyric_text, ""))}
        return {s: len(s) for s in strings}, {item.id: 100 for item in records}

    def counts(python, model, *, records):
        return {"labels_verified": True, "records": [
            {"id": row["id"], "tokens": 100, "supervised_tokens": 20} for row in records]}

    monkeypatch.setattr("persona_data.loom.tokenization.record_counts", record_counts)
    monkeypatch.setattr("persona_data.loom.tokenization.counts", counts)
    yield store, recipe, r
    store.connection.close()


def test_partial_audit_does_not_claim_complete_release(checkpoint):
    store, recipe, _ = checkpoint
    result = audit_pilot(store, recipe, 12, "TEST-python", "TEST-model")
    assert result["logical_dialogues"] == 1 and len(result["missing_slots"]) == 11
    assert result["factory_labels_verified"] and not result["ready_to_expand"]
    assert not result["dataset_release"] and not result["training_ready"]


def test_audit_preserves_input_contract_at_factory_boundary(checkpoint, monkeypatch):
    from persona_data.loom.release import factory_rows
    store, recipe, _ = checkpoint
    contract = {"input_policy": "no_identity_v1", "student_system_mode": "empty", "student_context": {}}
    monkeypatch.setattr("persona_data.loom.audit.factory_rows",
                        lambda r: [{**row, **contract} for row in factory_rows(r)])

    def counts(python, model, *, records):
        assert records and all(all(row.get(k) == v for k, v in contract.items()) for row in records)
        return {"labels_verified": True, "records": [
            {"id": row["id"], "tokens": 100, "supervised_tokens": 20} for row in records]}

    monkeypatch.setattr("persona_data.loom.tokenization.counts", counts)
    assert audit_pilot(store, recipe, 1, "TEST-python", "TEST-model")["factory_labels_verified"]


def test_completed_checkpoint_still_needs_factory_and_remains_immutable(checkpoint, tmp_path):
    store, recipe, _ = checkpoint
    assert not audit_pilot(store, recipe, 1)["ready_to_expand"]
    output = tmp_path / "audit"
    result = audit_pilot(store, recipe, 1, "TEST-python", "TEST-model", output)
    assert result["checkpoint_complete"] and result["factory_labels_verified"]
    assert not result["ready_to_expand"] and not result["milestone"]
    assert result["logical_supervision"]["supervised_assistant_turns"] == 12
    original = (output / "report.json").read_bytes()
    with pytest.raises(ValueError, match="immutable"):
        audit_pilot(store, recipe, 1, "TEST-python", "TEST-model", output)
    assert (output / "report.json").read_bytes() == original


def test_expansion_requires_the_full_twelve_dialogue_milestone(checkpoint):
    store, recipe, _ = checkpoint
    e = store.get("evidence", "e1")
    store.put("evidence", "e2", {**e, "id": "e2", "split": "validation", "document_id": "d2",
                                "group_ids": ["source:2"]})
    for slot in quota_slots(recipe)[1:12]:
        r = record(slot["turns"])
        r.id = slot["id"] + ":TEST"
        r.plan = r.plan.model_copy(update={k: v for k, v in slot.items() if k != "natural"})
        r.plan.run_fingerprint = "TEST-run"
        ref = "e2" if slot["split"] == "validation" else "e1"
        r.plan.evidence_ids = [ref]
        r.plan.group_ids = ["source:2" if ref == "e2" else "source:1", "family:" + r.plan.family]
        for note in r.annotations:
            note.public_claims[0].evidence_ids = [ref]
        r.lineage[0].parent_ids = [ref]
        r.messages[1].content += slot["id"]
        store.put("accepted", r.plan.id, r)
        save_review(store, r)
    result = audit_pilot(store, recipe, 12, "TEST-python", "TEST-model")
    assert result["milestone"] and result["ready_to_expand"]
    assert not result["dataset_release"] and not result["ready_for_release_checks"]
    store.put("quality_issue", "TEST-issue", {"recipe_id": recipe.id, "status": "open", "release_blocking": True})
    blocked = audit_pilot(store, recipe, 12, "TEST-python", "TEST-model")
    assert not blocked["checkpoint_complete"] and not blocked["ready_to_expand"]
    assert len(blocked["open_quality_issues"]) == 1 and not blocked["missing_slots"]


@pytest.mark.parametrize("damage", ["wrong_id", "unlabelled", "overlength", "not_verified"])
def test_actual_label_receipt_is_bound_and_has_targets(checkpoint, monkeypatch, damage):
    store, recipe, r = checkpoint
    def counts(*a, **kw):
        return {"labels_verified": damage != "not_verified", "records": [
            {"id": "other" if damage == "wrong_id" else r.id,
             "tokens": 4097 if damage == "overlength" else 100,
             "supervised_tokens": 0 if damage == "unlabelled" else 20}]}
    monkeypatch.setattr("persona_data.loom.tokenization.counts", counts)
    with pytest.raises(ValueError, match="Factory label/length"):
        audit_pilot(store, recipe, 1, "TEST-python", "TEST-model")


@pytest.mark.parametrize("damage", ["changed_content", "only_last_target"])
def test_audit_rejects_changed_review_or_missing_multiturn_supervision(checkpoint, damage):
    store, recipe, r = checkpoint
    if damage == "changed_content":
        r.messages[-1].content += " TEST changed after review"
    else:
        r.supervised_assistant_indices = [r.plan.turns - 1]
    # Simulate a corrupt external producer, bypassing Store's normal immutable write guard.
    with store.connection:
        import json
        store.connection.execute("UPDATE objects SET payload=? WHERE kind='accepted' AND id=?",
                                 (json.dumps(r.model_dump(mode="json")), r.plan.id))
    with pytest.raises(ValueError, match="different dialogue|every assistant"):
        audit_pilot(store, recipe, 1)


def test_segmentation_does_not_inflate_logical_count(checkpoint):
    store, recipe, original = checkpoint
    parts = []
    for i in range(2):
        part = record(6)
        part.id = original.id + f":part:{i}"
        part.plan = original.plan.model_copy(update={"turns": 6})
        part.messages[1].content += f" TEST part {i}"
        part.conversation_id = original.plan.id
        store.put("reviewed", part.id, part)
        save_review(store, part)
        parts.append(part.id)
    store.put("accepted_segments", original.plan.id, {"plan_id": original.plan.id, "record_ids": parts})
    result = audit_pilot(store, recipe, 12, "TEST-python", "TEST-model")
    assert result["logical_dialogues"] == 1 and result["training_segments"] == 2
    assert not result["ready_to_expand"] and len(result["missing_slots"]) == 11
