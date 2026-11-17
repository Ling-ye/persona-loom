"""Synthetic source fixtures for delegated provenance, never actual approvals."""
import copy

import pytest
from test_loom_pilot import source_fixture
from test_loom_pipeline import evidence

from persona_data.loom.contracts import EvidenceItem
from persona_data.loom.delegated_sources import import_delegated_interviews, import_delegated_sources
from persona_data.loom.pilot import natural_evidence
from persona_data.loom.store import Store
from persona_data.models import digest


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "store") as value:
        yield value


def reviewed(store, *, decision="accept"):
    capture, candidate = source_fixture(store)
    raw = candidate.model_dump()
    return capture, raw, make_audit(store, raw, decision=decision)


def make_audit(store, raw, *, decision="accept"):
    authorization = {"kind": "delegated_source_review_authorization_v1",
        "origin": "current_conversation_user_message", "user_statement": "TEST ONLY explicit delegation",
        "scope": "TEST ONLY source text review", "initial_bundle_id": "synthetic-test-bundle",
        "reviewer_kind": "agent", "teacher_model": "test", "requested_service_tier": "fast",
        "training_authorized": False, "audio_verification_claimed": False}
    authorization["id"] = "source-authorization-" + digest(authorization)
    store.put("source_authorization", authorization["id"], authorization)
    label = {"candidate_id": raw["id"], "decision": decision, "reason": "TEST ONLY exact-source audit",
             "translation_zh": "我选择了蓝色。", "limitations": ["synthetic fixture"]}
    audit_input = {"review_scope": "agent-authorized text-only source review", "candidates": [raw]}
    call = {"purpose": "delegated_source_text_audit_v1", "result": {"items": [label]},
        "model": "test", "service_tier": "fast", "prompt": "TEST ONLY source audit",
        "prompt_sha256": digest("TEST ONLY source audit"), "task_data_sha256": digest(audit_input)}
    call_id = digest(call)
    store.put("teacher_call", call_id, call)
    audit = {"candidate_hashes": {raw["id"]: digest(raw)}, "items": [label],
        "authorization_id": authorization["id"], "call_id": call_id,
        "prompt_sha256": call["prompt_sha256"], "audit_input": audit_input}
    return audit


def test_delegated_import_retains_caption_and_truthful_provenance(store):
    capture, candidate, audit = reviewed(store)
    result = import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    assert import_delegated_sources(store, [candidate], {candidate["id"]: audit}) == result
    assert result["accepted"] == 1
    e = next(iter(natural_evidence(store).values()))
    assert e.quote == candidate["reply"] and e.meaning == audit["items"][0]["translation_zh"]
    assert e.agent_verification and e.human_verification is None and e.auto_captions
    assert "human_verification" not in e.model_dump()
    assert store.get("source_capture", capture["id"]) == capture
    assert store.get("source_review", e.agent_verification)["audio_verified"] is False
    assert e.uses == ["expression", "reaction"]


@pytest.mark.parametrize("mutation", ["no_authorization", "decision", "translation", "prompt", "input", "hash", "raw"])
def test_delegated_audit_cannot_be_forged_or_rebound(store, mutation):
    _, candidate, audit = reviewed(store)
    candidate, audit = copy.deepcopy(candidate), copy.deepcopy(audit)
    if mutation == "no_authorization":
        audit["authorization_id"] = "not-authorized"
    elif mutation == "decision":
        audit["items"][0]["decision"] = "revise"
    elif mutation == "translation":
        audit["items"][0]["translation_zh"] = "invented claim"
    elif mutation == "prompt":
        audit["prompt_sha256"] = "changed"
    elif mutation == "input":
        audit["audit_input"]["candidates"][0]["reply"] = "different text"
    elif mutation == "hash":
        audit["candidate_hashes"][candidate["id"]] = "wrong"
    else:
        candidate["reply"] = "invented Japanese"
    with pytest.raises(ValueError):
        import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    assert not store.objects("evidence") and not store.objects("source_review")


def test_rejected_caption_never_becomes_evidence(store):
    _, candidate, audit = reviewed(store, decision="reject")
    result = import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    assert result["accepted"] == 0 and not natural_evidence(store)
    assert store.objects("source_review")[0]["reviewer"] == "agent"


@pytest.mark.parametrize("change", [{"uses": ["fact"]}, {"attribution": "unknown"}, {"human_verification": "fake-human"}])
def test_text_review_cannot_grant_facts_or_human_status(store, change):
    _, candidate, audit = reviewed(store)
    import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    raw = next(iter(natural_evidence(store).values())).model_dump()
    with pytest.raises(ValueError):
        EvidenceItem.model_validate({**raw, **change})


def test_optional_agent_field_preserves_old_canonical_hash(store):
    _, candidate, audit = reviewed(store)
    import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    raw = next(iter(natural_evidence(store).values())).model_dump()
    raw.pop("agent_verification")
    raw["human_verification"] = "TEST existing human receipt"
    assert EvidenceItem.model_validate(raw).model_dump() == raw


def test_modified_evidence_fails_preflight_receipt_recheck(store):
    _, candidate, audit = reviewed(store)
    import_delegated_sources(store, [candidate], {candidate["id"]: audit})
    original_get = store.get
    def tampered(kind, key):
        value = original_get(kind, key)
        if kind == "evidence":
            value["meaning"] = "unreviewed translation"
        return value
    store.get = tampered
    with pytest.raises(ValueError, match="reviewed text"):
        natural_evidence(store)


def interview_fixture(store):
    parent = evidence().model_copy(update={"uses": ["fact"]})
    store.put("evidence", parent.id, parent)
    store.put("source_version", parent.version_id, {"payload": {"text": "質問：歌？\n歌った。"}})
    raw = {"id": "interview-test", "source_evidence_id": parent.id,
        "source_evidence_sha256": digest(parent.model_dump()),
        **{k: getattr(parent, k) for k in ("document_id", "version_id", "source_sha256", "url", "split", "group_ids", "start", "end", "speaker")},
        "reply": parent.quote, "question": parent.preceding_question, "question_origin": "source_field",
        "before": parent.context_before, "after": parent.context_after, "situation": "TEST interview"}
    return parent, raw, make_audit(store, raw)


def test_interview_import_preserves_fact_and_does_not_count_as_live(store):
    parent, candidate, audit = interview_fixture(store)
    result = import_delegated_interviews(store, [candidate], {candidate["id"]: audit})
    assert import_delegated_interviews(store, [candidate], {candidate["id"]: audit}) == result
    assert result["accepted"] == 1 and natural_evidence(store) == {}
    assert store.get("evidence", parent.id) == parent.model_dump()
    imported = store.get("evidence", result["evidence_ids"][0])
    assert imported["uses"] == ["expression", "reaction"]
    assert imported["source_sha256"] == parent.source_sha256 and imported["agent_verification"]


@pytest.mark.parametrize("field,value", [("question", "invented question"), ("reply", "invented quote"),
                                        ("source_evidence_sha256", "wrong"), ("split", "validation")])
def test_interview_import_rejects_source_drift_before_writes(store, field, value):
    _, candidate, audit = interview_fixture(store)
    candidate[field] = value
    with pytest.raises(ValueError):
        import_delegated_interviews(store, [candidate], {candidate["id"]: audit})
    assert not store.objects("interaction") and not store.objects("source_review")
