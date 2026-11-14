"""Explicitly delegated, text-only source review; never a human/audio receipt.

Candidate text is immutable. Cropping or replacing an unclear caption requires
a new exact-span candidate and a new audit. Machine review grants expression
reference use only, never new biographical facts or permission to train.
"""
from __future__ import annotations

from ..models import digest
from .contracts import EvidenceItem, InteractionFragment, Transform
from .sources import SourceCandidate, verify_candidate


def authorization_at(store, authorization_id):
    value = store.get("source_authorization", authorization_id)
    body = {k: v for k, v in value.items() if k != "id"}
    if (value.get("id") != authorization_id or authorization_id != "source-authorization-" + digest(body)
            or value.get("kind") != "delegated_source_review_authorization_v1"
            or value.get("origin") != "current_conversation_user_message"
            or not value.get("user_statement", "").strip()
            or not value.get("initial_bundle_id") or not value.get("scope", "").strip()
            or value.get("reviewer_kind") != "agent"
            or value.get("training_authorized") is not False
            or value.get("audio_verification_claimed") is not False):
        raise ValueError("Delegated source review requires a bound explicit user authorization")
    return value


def verify_agent_receipt(store, receipt, candidate, *, evidence=None):
    authorization = authorization_at(store, receipt["authorization_id"])
    label = receipt["label"]
    if (receipt.get("reviewer") != "agent" or receipt.get("method") != "caption_or_article_text_only"
            or receipt.get("audio_verified") is not False
            or receipt.get("candidate_id") != candidate["id"]
            or receipt.get("candidate_sha256") != digest(candidate)
            or label.get("candidate_id") != candidate["id"]
            or label.get("decision") not in {"accept", "reject"}
            or not label.get("reason", "").strip()):
        raise ValueError("Delegated source receipt does not bind the reviewed candidate")
    call = store.get("teacher_call", receipt["review_call_id"])
    verdicts = [v for v in call["result"]["items"] if v["candidate_id"] == candidate["id"]]
    if (call["purpose"] != "delegated_source_text_audit_v1" or len(verdicts) != 1
            or digest(verdicts[0]) != digest(label)
            or call.get("model") != authorization.get("teacher_model")
            or call.get("service_tier") != authorization.get("requested_service_tier")
            or call.get("prompt_sha256") != receipt.get("prompt_sha256")):
        raise ValueError("Delegated source receipt differs from the actual teacher audit")
    # Bind the exact input too: a matching ID in a result alone is insufficient.
    audit_input = receipt["audit_input"]
    if (digest(audit_input) != call.get("task_data_sha256")
            or not any(digest(c) == digest(candidate) for c in audit_input.get("candidates", []))):
        raise ValueError("Teacher audit input does not contain the exact candidate")
    # Keep the prompt digest check independent of the formatted input representation.
    if digest(call["prompt"]) != receipt["prompt_sha256"]:
        raise ValueError("Teacher audit prompt changed")
    if label["decision"] == "accept" and (
            not label.get("translation_zh", "").strip() or "字幕不清" in label["translation_zh"]):
        raise ValueError("Accepted delegated source needs a clear reviewed translation")
    if evidence is not None:
        if (label["decision"] != "accept" or evidence.quote != candidate["reply"]
                or evidence.meaning != label["translation_zh"]
                or evidence.speaker != candidate["speaker"]
                or evidence.preceding_question != candidate["question"]
                or evidence.document_id != candidate["document_id"] or evidence.split != candidate["split"]
                or evidence.human_verification is not None
                or evidence.agent_verification != "source-review-" + digest(receipt)):
            raise ValueError("Delegated evidence differs from its reviewed text")
    return authorization


def receipt_from_audit(store, candidate, audit):
    labels = [v for v in audit["items"] if v["candidate_id"] == candidate["id"]]
    if len(labels) != 1 or audit["candidate_hashes"].get(candidate["id"]) != digest(candidate):
        raise ValueError("Audit does not bind this exact candidate")
    receipt = {"candidate_id": candidate["id"], "candidate_sha256": digest(candidate),
        "label": labels[0], "reviewer": "agent", "authorization_id": audit["authorization_id"],
        "method": "caption_or_article_text_only", "audio_verified": False,
        "review_call_id": audit["call_id"], "prompt_sha256": audit["prompt_sha256"],
        "audit_input": audit["audit_input"]}
    verify_agent_receipt(store, receipt, candidate)
    return receipt


def import_delegated_sources(store, candidates, audits):
    """Import a fully audited batch after validating all entries before writes."""
    if not candidates or len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Missing or duplicate delegated source candidates")
    existing = {d["candidate_id"]: d for d in store.objects("source_decision")}
    intervals = {}
    for item in store.objects("natural_evidence"):
        c = store.get("source_candidate", item["candidate_id"])
        intervals.setdefault(c["document_id"], []).append((c["id"], c["start_seconds"], c["end_seconds"]))
    staged = []
    for raw in candidates:
        c = SourceCandidate.model_validate(raw)
        capture = verify_candidate(store, c)
        if digest(store.get("source_candidate", c.id)) != digest(raw):
            raise ValueError("Delegated source candidate changed")
        receipt = receipt_from_audit(store, raw, audits[c.id])
        review_id = "source-review-" + digest(receipt)
        if c.id in existing and existing[c.id]["review_id"] != review_id:
            raise ValueError("Previous source decision is immutable; create a new candidate")
        if receipt["label"]["decision"] == "accept":
            if c.speaker != "ヰ世界情緒":
                raise ValueError("Delegated source speaker must be identified")
            for ident, start, end in intervals.setdefault(c.document_id, []):
                if ident != c.id and max(start, c.start_seconds) < min(end, c.end_seconds):
                    raise ValueError("Overlapping candidates cannot count as independent interactions")
            intervals[c.document_id].append((c.id, c.start_seconds, c.end_seconds))
        staged.append((c, capture, receipt, review_id))
    accepted = []
    for c, capture, receipt, review_id in staged:
        store.put("source_review", review_id, receipt)
        store.put("source_decision", c.id, {"candidate_id": c.id, "label_sha256": digest(receipt["label"]),
                                           "review_id": review_id})
        if receipt["label"]["decision"] == "reject":
            continue
        text = (c.question + "\n" if c.question else "") + c.reply
        start = len(text) - len(c.reply)
        version = "agent-text-review-" + digest([review_id, text])
        store.put("source_transcript", version, {"id": version, "text": text, "source_sha256": digest(text),
            "capture_id": capture["id"], "review_id": review_id, "url": c.url,
            "start_seconds": c.start_seconds, "end_seconds": c.end_seconds})
        e = EvidenceItem(id="natural-" + digest([version, start]), document_id=c.document_id,
            version_id=version, source_sha256=digest(text), url=c.url, source_type="live",
            source_ids=["natural-agent-reviewed-v1"], quote=c.reply, meaning=receipt["label"]["translation_zh"],
            speaker=c.speaker, attribution="first_person", start=start, end=len(text),
            context_before=c.question or c.before, context_after=c.after, preceding_question=c.question,
            time_locator=f"{c.start_seconds}:{c.end_seconds}", auto_captions=c.auto_captions,
            uses=["expression", "reaction"], status="eligible", agent_verification=review_id,
            limitations=["自动字幕仅经委托机器文本核查，未听音频；只供表达参照，不新增事实或长期偏好"]
                        + receipt["label"]["limitations"],
            group_ids=["document:" + c.document_id, "event:" + c.event_group], split=c.split,
            lineage=[Transform(operation="original", parent_ids=[capture["id"], review_id], actor="agent-text-review")])
        interaction = InteractionFragment(id="interaction-" + e.id, evidence_id=e.id,
            question=c.question, reply=c.reply, before=c.question or c.before, after=c.after, speaker=c.speaker,
            occasion=c.title, locator=f"{c.url}#t={c.start_seconds},{c.end_seconds}",
            question_origin="source_field" if c.question else "missing", translation_zh=e.meaning, lineage=e.lineage)
        store.put("evidence", e.id, e)
        store.put("interaction", interaction.id, interaction)
        store.put("natural_evidence", e.id, {"evidence_id": e.id, "interaction_id": interaction.id,
            "candidate_id": c.id, "review_id": review_id, "capture_id": capture["id"]})
        accepted.append(e.id)
    return {"reviewed": len(staged), "accepted": len(accepted), "reviewer": "agent", "evidence_ids": accepted}


def verify_interview_candidate(store, candidate):
    from .legacy import recover_question
    parent = store.get("evidence", candidate["source_evidence_id"])
    source = store.get("source_version", parent["version_id"])["payload"]
    text = source["text"]
    question, origin = recover_question(text, parent["start"], parent["preceding_question"])
    if (digest(parent) != candidate["source_evidence_sha256"] or parent["status"] != "eligible"
            or parent["auto_captions"] or parent["attribution"] != "first_person"
            or parent["speaker"] != "ヰ世界情緒" or "fact" not in parent["uses"]
            or digest(text) != candidate["source_sha256"]
            or text[candidate["start"]:candidate["end"]] != candidate["reply"]
            or any(candidate[k] != parent[k] for k in (
                "document_id", "version_id", "source_sha256", "url", "split", "group_ids", "start", "end", "speaker"))
            or candidate["reply"] != parent["quote"] or candidate["question"] != question
            or candidate["question_origin"] != origin or candidate["before"] != parent["context_before"]
            or candidate["after"] != parent["context_after"]):
        raise ValueError("Interview candidate differs from its exact attributed source")
    return EvidenceItem.model_validate(parent)


def import_delegated_interviews(store, candidates, audits):
    if not candidates or len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Missing or duplicate interview candidates")
    used = {i["evidence_id"] for i in store.objects("interaction")}
    intervals = [r for r in store.objects("evidence") if r["id"] in used]
    staged = []
    for c in candidates:
        parent = verify_interview_candidate(store, c)
        receipt = receipt_from_audit(store, c, audits[c["id"]])
        review_id = "source-review-" + digest(receipt)
        evidence_id = "interview-expression-" + digest([parent.id, review_id])
        if receipt["label"]["decision"] == "accept":
            for other in intervals:
                if (other["id"] != evidence_id and other["document_id"] == parent.document_id
                        and max(other["start"], parent.start) < min(other["end"], parent.end)):
                    raise ValueError("Interview expression overlaps another interaction")
            intervals.append({**parent.model_dump(), "id": evidence_id})
        staged.append((c, parent, receipt, review_id, evidence_id))
    accepted = []
    for c, parent, receipt, review_id, evidence_id in staged:
        store.put("interview_candidate", c["id"], c)
        store.put("source_review", review_id, receipt)
        if receipt["label"]["decision"] == "reject":
            continue
        lineage = [Transform(operation="original", parent_ids=[parent.id, review_id], actor="agent-text-review")]
        raw = parent.model_dump()
        raw.update(id=evidence_id, uses=["expression", "reaction"], human_verification=None,
            agent_verification=review_id, meaning=receipt["label"]["translation_zh"],
            preceding_question=c["question"], lineage=[t.model_dump() for t in lineage],
            limitations=parent.limitations + ["委托机器核对的公开访谈表达参照；不计作自然直播、不新增事实"]
                        + receipt["label"]["limitations"])
        e = EvidenceItem.model_validate(raw)
        interaction = InteractionFragment(id="interaction-" + e.id, evidence_id=e.id, question=c["question"],
            reply=e.quote, before=e.context_before, after=e.context_after, speaker=e.speaker,
            occasion=c["situation"], locator=e.url, question_origin=c["question_origin"],
            translation_zh=e.meaning, lineage=lineage)
        store.put("evidence", e.id, e)
        store.put("interaction", interaction.id, interaction)
        store.put("delegated_interview", e.id, {"evidence_id": e.id, "candidate_id": c["id"], "review_id": review_id})
        accepted.append(e.id)
    return {"reviewed": len(staged), "accepted": len(accepted), "reviewer": "agent", "evidence_ids": accepted}


def verify_delegated_interviews(store):
    bound = {}
    for item in store.objects("delegated_interview"):
        e = EvidenceItem.model_validate(store.get("evidence", item["evidence_id"]))
        c = store.get("interview_candidate", item["candidate_id"])
        verify_interview_candidate(store, c)
        receipt = store.get("source_review", item["review_id"])
        verify_agent_receipt(store, receipt, c, evidence=e)
        if e.status != "eligible" or e.agent_verification != item["review_id"]:
            raise ValueError("Interview evidence lacks its bound delegated review")
        bound[e.id] = e
    return bound
