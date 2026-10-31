"""Publishing must verify real optimized call formats without invoking teachers."""
from copy import deepcopy
import json

import pytest

from test_character_efficiency import efficient_recipe
from test_character_pipeline import FixtureTeacher
from test_character_voice import voice_plan
from test_character_voice import voice_store as voice_store

from persona_data.loom.character_authorization import register_authorization, verify_data_reviews
from persona_data.loom.character_data_review import audit_record
from persona_data.loom.contracts import PersonaSpec
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.prompt_packing import MARKER, unpack
from persona_data.loom.store import write_json
from persona_data.loom.teacher import Teacher
from persona_data.models import Generation, digest


class AuditBackend:
    config = Generation(reasoning_effort="high", worker_profile="structured_v1")
    last_receipt = None

    def __init__(self):
        self.calls = []

    def generate(self, prompt, schema):
        self.calls.append(prompt)
        data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
        admission = {"accepted": True, "reason": "Engineering-only task fixture",
                     "voice": "neutral_task", "functional_only": True,
                     "turns": [{"assistant_index": 0, "facts": True, "relationship": True,
                                "behavior": True, "memory": True, "expression": True,
                                "reason": "Task fixture"}]}
        if "record_sha256" not in data:
            return schema.model_validate(admission)
        ref = next(iter(data["style_references"]))
        turn = {"assistant_index": 0, "factual_support": True, "reaction_fit": True,
                "body_style": True, "continuity": True, "customization": True,
                "chinese_naturalness": True, "responsive": True, "reasons": [],
                "unsupported_claims": [], "memory_consistency": True, "history_used": [0],
                "continuity_explanation": "Current request",
                "style_comparison": {"reference_id": ref,
                    "source_quote": data["style_references"][ref]["quote"],
                    "reply_quote": data["body_without_markers"][0], "comparison": "Fixture source"}}
        return schema.model_validate({"turns": [turn], "admission": admission,
            "voice_assessment": {"decision": "neutral_task", "relationship_fit": True,
                "cues": [], "generic_patterns": [], "rationale": "Pure task fixture",
                "functional_only": True}, "needs_evidence": False, "evidence_gap": ""})


@pytest.fixture
def optimized_review(voice_store, tmp_path):
    store, character = voice_store
    recipe = efficient_recipe().model_copy(update={"character_id": character.id,
                                                   "behavior_id": character.behavior_id,
                                                   "scenario_families": character.scenario_families})
    recipe.optimization.efficiency.version = "character-efficiency/2"
    recipe.optimization.efficiency.expression_anchors = 8
    recipe.optimization.efficiency.ordinary_second_review_percent = 100
    teacher = Teacher(store, AuditBackend())
    teacher.efficiency = recipe.optimization.efficiency
    teacher.prompt_profile = recipe.optimization.prompt_profile
    store.put("run_binding", recipe.id, {"teacher": teacher.identity})
    auth_path = tmp_path / "auth.json"
    write_json(auth_path, {"kind": "character_data_authorization_v1",
        "origin": "current_conversation_user_message", "user_statement": "Fixture delegation",
        "reviewer": "agent", "scopes": ["data_admission", "data_calibration"],
        "model_human_review_authorized": False, "recipe_sha256": digest(recipe.model_dump(mode="json")),
        "character_sha256": character.fingerprint})
    auth = register_authorization(store, recipe, auth_path)
    raw = generate_dialogue(store, FixtureTeacher(), voice_plan(store, character),
                           PersonaSpec.model_validate(store.get("persona", character.persona_id)))
    reviewed = review_dialogue(store, teacher, raw)
    assert reviewed.reviews[-1].accepted
    record = reviewed.model_dump(mode="json")
    receipt = audit_record(store, teacher, recipe, record, auth)
    assert receipt["accepted"] and receipt["second_review"]["accepted"]
    return store, recipe, teacher, record, receipt


def test_full_v2_and_risk_review_publish_verification_is_read_only(optimized_review):
    store, recipe, teacher, record, receipt = optimized_review
    before = list(store.connection.execute("SELECT kind,id,sha256,payload FROM objects ORDER BY kind,id"))
    calls = len(teacher.backend.calls)
    assert verify_data_reviews(store, recipe, [record])
    assert len(teacher.backend.calls) == calls == 2
    assert list(store.connection.execute("SELECT kind,id,sha256,payload FROM objects ORDER BY kind,id")) == before


def test_direct_final_round_retains_full_worker_identity_and_projected_input(optimized_review):
    store, recipe, teacher, record, receipt = optimized_review
    audit_record(store, teacher, recipe, record, receipt["authorization_id"],
                 audit_round="final_complete_multiturn")
    assert verify_data_reviews(store, recipe, [record])
    assert len(teacher.backend.calls) == 3


def corrupt_fixture(store, kind, ident, value):
    # Simulate tampered on-disk evidence, including a forged object digest.
    # Production Store.put correctly refuses these mutations.
    store.connection.execute("UPDATE objects SET sha256=?,payload=? WHERE kind=? AND id=?",
                             (digest(value), json.dumps(value, ensure_ascii=False), kind, ident))


@pytest.mark.parametrize("change", [
    "prompt", "worker_identity", "raw_legacy_failure", "raw_admission_failure",
    "receipt_input", "receipt_record", "secondary_missing_call",
    "secondary_failure", "secondary_record_hash", "secondary_missing_record",
    "primary_turn_receipt", "missing_unified_receipt", "changed_record_rebound",
])
def test_optimized_replay_rejects_tampering_and_missing_evidence(optimized_review, change):
    store, recipe, teacher, record, receipt = optimized_review
    call = store.get("teacher_call", receipt["call_id"])
    second_id = receipt["second_review"]["record_id"]
    second_call_id = store.get("review_provenance", second_id)["call_id"]
    if change == "prompt":
        call["prompt"] += " tampered"
    elif change == "worker_identity":
        call["worker_instructions_sha256"] = "tampered"
    elif change == "raw_legacy_failure":
        call["result"]["turns"][0]["factual_support"] = False
    elif change == "raw_admission_failure":
        call["result"]["admission"]["turns"][0]["facts"] = False
    elif change in {"receipt_input", "receipt_record", "secondary_record_hash"}:
        revised = deepcopy(receipt)
        if change == "secondary_record_hash":
            revised["second_review"]["sha256"] = "tampered"
        else:
            revised["input_sha256" if change == "receipt_input" else "record_sha256"] = "tampered"
        store.connection.execute("DELETE FROM objects WHERE kind='character_data_review'")
        store.put("character_data_review", digest(revised), revised)
    elif change == "secondary_missing_call":
        store.connection.execute("DELETE FROM objects WHERE kind='teacher_call' AND id=?", (second_call_id,))
    elif change == "secondary_failure":
        second = store.get("teacher_call", second_call_id)
        second["result"]["voice_assessment"]["decision"] = "generic"
        corrupt_fixture(store, "teacher_call", second_call_id, second)
    elif change == "secondary_missing_record":
        store.connection.execute("DELETE FROM objects WHERE kind='reviewed' AND id=?", (second_id,))
    elif change == "primary_turn_receipt":
        row = store.get("turn_review", record["id"])
        row["turns"][0]["facts"] = "tampered"
        corrupt_fixture(store, "turn_review", record["id"], row)
    elif change == "missing_unified_receipt":
        store.connection.execute("DELETE FROM objects WHERE kind='unified_review'")
    else:
        record = deepcopy(record)
        record["messages"][-1]["content"] += " changed"
        revised = {**receipt, "record_sha256": digest(record)}
        store.connection.execute("DELETE FROM objects WHERE kind='character_data_review'")
        store.put("character_data_review", digest(revised), revised)
    if change in {"prompt", "worker_identity", "raw_legacy_failure", "raw_admission_failure"}:
        corrupt_fixture(store, "teacher_call", receipt["call_id"], call)
    with pytest.raises(ValueError, match="differs"):
        verify_data_reviews(store, recipe, [record])
