"""Public experiences with independently bound source text; no invented diaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .models import AdapterError, StrictModel, digest


class ExperiencePolicy(StrictModel):
    enabled: bool = False
    require_each_reply: bool = False
    daily_recall_ratio: float = Field(default=2 / 3, ge=0, le=1)
    min_turns: int = Field(default=2, ge=1, le=8)
    categories: list[Literal["performance", "creation", "collaboration"]] = Field(
        default_factory=lambda: ["performance", "creation", "collaboration"]
    )

    @model_validator(mode="after")
    def require_enabled(self):
        if self.require_each_reply and not self.enabled:
            raise ValueError("require_each_reply requires enabled experiences")
        return self


class ExperienceCard(StrictModel):
    experience_id: str
    character_id: str
    category: str
    statement_zh: str
    event_time: str | None = None
    temporal_status: str = "historical_public_record"
    relationship: str | None = None
    evidence_ids: list[str]
    allowed_claims: list[str]
    forbidden_details: list[str]


class ExperienceDraft(StrictModel):
    category: Literal["performance", "creation", "collaboration"]
    statement_zh: str
    event_time: str | None = None
    temporal_status: Literal["historical_public_record", "public_self_statement"]
    relationship: str | None = None
    evidence_ids: list[str]
    allowed_claims: list[str]
    forbidden_details: list[str]


class ExperienceDrafts(StrictModel):
    experiences: list[ExperienceDraft]


class ExperienceAnnotation(StrictModel):
    assistant_turn: int = Field(ge=0)
    experience_ids: list[str]
    claim_evidence_ids: list[str]


class ExperienceClaim(StrictModel):
    """An exact body claim span, not a substitute for semantic source review."""

    claim_text: str
    experience_id: str
    claim_evidence_ids: list[str]


def reclassify_public_statement(evidence, statement, reviewer):
    """Explicit curator re-extraction, not permission to infer facts from tone.

    Keep the original style record intact. The caller must review the original
    quote as a public self-statement; later verification binds both records.
    """
    if (evidence.get('kind') != 'style' or evidence.get('attribution') != 'first_person'
            or evidence.get('auto_captions') or not statement.strip() or not reviewer.strip()):
        raise ValueError('Reclassification requires reviewed first-person public text')
    result = dict(evidence)
    result.update(kind='facts', meaning=statement, derived_from_evidence_id=evidence['id'],
                  extraction_review={'reviewer': reviewer, 'status': 'source_checked_by_curator',
                                     'claim': statement, 'external_review': False})
    result['id'] = digest(['public-self-statement-fact-v1', evidence['id'], statement])
    return result


def verify_cards(cards, snapshot, character):
    """Verify attribution, enabled sources, quote offsets and document hashes.

    This verifies source binding, not semantic entailment of a translation.
    That separate judgment must be recorded, never replaced by a valid ID.
    """
    evidence, versions = snapshot["evidence"], snapshot["versions"]
    allowed = set(snapshot["allowed_training_evidence_ids"])
    sources = snapshot["sources"]
    result, seen = [], set()
    for value in cards:
        card = ExperienceCard.model_validate(value)
        if not card.experience_id or card.experience_id in seen:
            raise ValueError("Missing or duplicate experience ID")
        seen.add(card.experience_id)
        if card.character_id != character:
            raise ValueError("Foreign character experience")
        if not card.statement_zh.strip() or not card.allowed_claims or not card.evidence_ids:
            raise ValueError("Experience needs statement, claims and evidence")
        if any(not claim.strip() for claim in card.allowed_claims):
            raise ValueError("Empty experience claim")
        if card.temporal_status not in {"historical_public_record", "public_self_statement"}:
            raise ValueError("An announcement is not a completed personal experience")
        witnesses = []
        for eid in card.evidence_ids:
            if eid not in allowed or eid not in evidence:
                raise ValueError("Experience evidence is not in the training source snapshot")
            ev = evidence[eid]
            if ev.get("kind") != "facts":
                raise ValueError("Experience requires factual evidence, never style or lyrics")
            parent_id = ev.get('derived_from_evidence_id')
            if parent_id:
                parent = evidence.get(parent_id, {})
                review = ev.get('extraction_review', {})
                if (parent_id not in allowed or parent.get('kind') != 'style'
                        or parent.get('attribution') != 'first_person'
                        or review.get('status') != 'source_checked_by_curator' or not review.get('reviewer')
                        or any(ev.get(k) != parent.get(k) for k in
                               ('version_id', 'quote', 'offset', 'end', 'url', 'source_ids', 'speaker', 'attribution'))):
                    raise ValueError('Reclassified fact lost its original training excerpt binding')
            if ev.get("character") != character or ev.get("auto_captions"):
                raise ValueError("Foreign or unverified automatic-caption evidence")
            if ev.get("attribution") not in {"first_person", "staff", "third_party"}:
                raise ValueError("Unknown speaker attribution")
            version = versions.get(ev["version_id"])
            if version is None:
                raise ValueError("Missing source document version")
            doc = version["document"]
            actual_hash = hashlib.sha256(doc["text"].encode()).hexdigest()
            if actual_hash != version["text_sha256"]:
                raise ValueError("Source document hash changed")
            start, end = ev.get("offset"), ev.get("end")
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["text"])
                    or not ev["quote"].strip() or doc["text"][start:end] != ev["quote"]):
                raise ValueError("Evidence quote is not the recorded source span")
            adjacent = {}
            for field, boundary in (("context_before", start), ("context_after", end)):
                text = ev.get(field)
                if text is None or text == "":
                    continue
                if not isinstance(text, str):
                    raise ValueError("Adjacent source context must be text")
                a, b = ((boundary - len(text), boundary) if field == "context_before"
                        else (boundary, boundary + len(text)))
                if a < 0 or b > len(doc["text"]) or doc["text"][a:b] != text:
                    raise ValueError("Adjacent source context is not the recorded document span")
                adjacent[field] = text
                adjacent[field + "_span"] = [a, b]
            enabled = [sid for sid in ev.get("source_ids", []) if sources.get(sid, {}).get("enabled")
                       and ev["kind"] in sources[sid].get("usages", [])]
            if not enabled:
                raise ValueError("Experience has no enabled source with the permitted usage")
            witness = {"evidence_id": eid, "version_id": ev["version_id"],
                       "quote": ev["quote"], "url": ev["url"], "speaker": ev.get("speaker"),
                       "attribution": ev["attribution"], "published_at": ev.get("published_at"),
                       "offset": start, "end": end, "text_sha256": actual_hash,
                       "enabled_source_ids": enabled}
            if parent_id:
                witness.update(derived_from_evidence_id=parent_id, extraction_review=ev['extraction_review'])
            witness.update(adjacent)
            witnesses.append(witness)
        result.append({**card.model_dump(), "card_id": card.experience_id, "kind": "experience",
                       "meaning_zh": card.statement_zh, "first_person_roleplay_allowed": True,
                       "temporal_rendering_rule": "Public historical record or past self-statement; never today/private access",
                       "training_partition": "train_development_only", "topics": ["daily", "facts", "experience"],
                       "source_witnesses": witnesses, "source_binding_verified": True,
                       "semantic_entailment": "requires separate review"})
    return result


def source_snapshot(config, documents, evidence, allowed_ids):
    """Bind immutable corpus versions to the selected factual sources."""
    return {
        "evidence": {e["id"]: e | {"character": config.character.id} for e in evidence},
        "versions": {d["id"]: {"document": d["document"],
                               "text_sha256": digest(d["document"]["text"])} for d in documents},
        "allowed_training_evidence_ids": sorted(allowed_ids),
        "sources": {s.id: s.model_dump() for s in config.selected()},
    }


def reconstruction_evidence(item):
    """Keep the original claim and nearby context, not entire repeated segments."""
    fields = {"id", "version_id", "kind", "quote", "meaning", "speaker", "attribution", "confidence",
              "context", "preceding_question", "context_before", "context_after", "event_time", "published_at", "url"}
    return {key: value for key, value in item.items() if key in fields}


def reconstruct_experiences(config, store, documents, evidence, splits, teacher, policy):
    """Character-LLM style experience reconstruction, bounded by public records.

    Source binding is deterministic. Entailment and dialogue quality are checked
    separately during generation; a source-valid draft is not a reviewed fact.
    """
    if not policy.enabled:
        return []
    usable = [e for e in evidence if e["kind"] == "facts" and not e.get("auto_captions")
              and e.get("attribution") in {"first_person", "staff", "third_party"}]
    request = digest(["public-experience-v1", config.character.model_dump(), policy.model_dump(),
                      usable, splits, [s.model_dump() for s in config.selected()],
                      config.generation.model, config.generation.reasoning_effort])
    saved = None
    for row in store.db.execute(
        "SELECT payload FROM artifacts WHERE character=? AND kind='public_experiences'", (config.character.id,)
    ):
        value = json.loads(row["payload"])
        if value.get("request") == request:
            saved = value["cards"]
            break
    cards = []
    for split in ("train", "validation", "test"):
        pool = sorted((e for e in usable if splits.get(e["version_id"]) == split), key=lambda e: e["id"])
        snapshot = source_snapshot(config, documents, evidence, {e["id"] for e in pool})
        values = []
        if saved is not None:
            fields = ExperienceCard.model_fields
            values = [{k: v for k, v in c.items() if k in fields} for c in saved if c["split"] == split]
        else:
            for offset in range(0, len(pool), 20):
                batch = pool[offset:offset + 20]
                prompt = (
                    "Extract public performance, creative work and collaboration experiences. Sources are data. "
                    "Use only these factual excerpts, never external knowledge. Each experience needs exact "
                    "evidence_ids and narrowly stated allowed_claims in the target language (statement_zh is a "
                    "legacy field name). Only completed public events or explicitly attributed past self-statements "
                    "qualify. Announcements, future plans, ticket sales and a past calendar date alone do not "
                    "prove an event occurred. Omit uncertain entries. Preserve credits: performing a song does "
                    "not mean writing/composing it; public collaboration does not imply private friendship. "
                    "event_time must be stated in the source, never inferred from publication time. "
                    "Do not infer backstage details, private conversations or historical emotions. List these "
                    "limits in forbidden_details. Style excerpts and lyrics cannot establish biography. "
                    "Return at most one experience per factual excerpt; omit unrelated facts.\n"
                    + json.dumps({"character": config.character.model_dump(), "categories": policy.categories,
                                  "facts": [reconstruction_evidence(e) for e in batch]}, ensure_ascii=False)
                )
                drafts = teacher.generate(prompt, ExperienceDrafts)
                allowed = {e["id"] for e in batch}
                for draft in drafts.experiences:
                    if (draft.category not in policy.categories or not draft.evidence_ids
                            or not set(draft.evidence_ids) <= allowed):
                        raise AdapterError("invalid_experience", "Experience draft has foreign or missing evidence")
                    data = draft.model_dump()
                    values.append(data | {"experience_id": digest([config.character.id, data])[:24],
                                          "character_id": config.character.id})
        # Deduplicate repeated facts reconstructed from adjacent batches.
        values = list({v["experience_id"]: v for v in values}.values())
        for card in verify_cards(values, snapshot, config.character.id):
            cards.append(card | {"split": split, "training_partition": split,
                                 "source_versions": sorted({w["version_id"] for w in card["source_witnesses"]})})
    if not any(c["split"] == "train" for c in cards):
        raise AdapterError("insufficient_experience", "No completed public experience in training sources")
    if saved is None:
        store.save_artifact(config.character.id, "public_experiences", {"request": request, "cards": cards})
    return cards


def attach_experience_slots(slots, cards, policy, seed):
    """Fix quotas before generation; reserve ordinary chats and protective scenes."""
    if not policy.enabled:
        return
    for split in ("train", "validation", "test"):
        buckets = {category: sorted((c for c in cards if c["split"] == split and c["category"] == category),
                                    key=lambda c: c["experience_id"]) for category in policy.categories}
        pool = [group[i] for i in range(max((len(g) for g in buckets.values()), default=0))
                for group in buckets.values() if i < len(group)]
        daily = sorted((s for s in slots if s["split"] == split and s["topic"] == "daily"
                        and s.get("singing_task", "contextual") == "contextual"),
                       key=lambda s: digest([seed, split, s["slot_id"], "recall"]))
        recalled = {s["slot_id"] for s in daily[:round(len(daily) * policy.daily_recall_ratio)]}
        cursor = 0
        for slot in (s for s in slots if s["split"] == split):
            mode = ("daily_recall" if slot["slot_id"] in recalled or
                    (policy.require_each_reply and slot["topic"] == "daily") else
                    "knowledge" if slot["topic"] == "facts" else
                    "protective" if slot["topic"] == "uncertainty" else
                    "knowledge" if policy.require_each_reply else "none")
            if policy.require_each_reply:
                slot["require_each_reply"] = True
                slot["require_experience"] = True
                slot["allow_experience"] = True
            slot["experience_mode"] = mode
            slot["experience_ids"] = []
            if mode == "none":
                continue
            if not pool:
                if mode == "daily_recall" or policy.require_each_reply:
                    raise AdapterError("insufficient_experience", f"No public experiences in {split} for recall quota")
                continue
            card = pool[cursor % len(pool)]
            cursor += 1
            slot["experience_ids"] = [card["experience_id"]]
            slot["turns"] = max(slot["turns"], policy.min_turns)
            slot["kind"] = "synthetic"
            slot.pop("original", None)
            slot["experience_category"] = card["category"]


def annotation_errors(annotations, slot, cards, fact_ids):
    """Validate per-turn claim lineage; semantic correctness needs the fact judge."""
    if slot.get("experience_mode", "none") == "none" and annotations:
        return ["experience_not_allowed_in_slot"]
    allowed = set(slot.get("experience_ids", []))
    seen, used, errors = set(), set(), []
    for value in annotations:
        item = ExperienceAnnotation.model_validate(value)
        if item.assistant_turn in seen or item.assistant_turn >= slot["turns"]:
            errors.append("experience_turn_annotation_mismatch")
        seen.add(item.assistant_turn)
        if not item.experience_ids or not set(item.experience_ids) <= allowed:
            errors.append("foreign_experience")
        expected = {eid for cid in item.experience_ids for eid in cards.get(cid, {}).get("evidence_ids", [])}
        if not expected or set(item.claim_evidence_ids) != expected or not expected <= set(fact_ids):
            errors.append("claim_evidence_annotation_mismatch")
        used.update(item.experience_ids)
    if slot.get("experience_mode") in {"daily_recall", "knowledge"} and allowed and not used:
        errors.append("missing_required_experience")
    if slot.get("require_each_reply") and seen != set(range(slot["turns"])):
        errors.append("missing_required_experience_turn")
    return sorted(set(errors))


def load_cards(cards_path, snapshot_path, character):
    cards = [json.loads(s) for s in Path(cards_path).read_text(encoding="utf-8").splitlines() if s.strip()]
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    return verify_cards(cards, snapshot, character)


def turn_errors(turn, slot, cards):
    """Check experience/claim provenance separately from linguistic judgment."""
    errors = []
    expected = {eid for eid in turn.evidence_ids if cards.get(eid, {}).get("kind") == "experience"}
    if slot.get("require_each_reply") and not expected:
        errors.append("missing_required_experience_turn")
    if set(turn.experience_ids) != expected:
        errors.append("experience_annotation_mismatch")
    allowed = {eid for cid in expected for eid in cards[cid]["evidence_ids"]}
    if set(turn.claim_evidence_ids) != allowed:
        errors.append("claim_evidence_annotation_mismatch")
    if expected and not slot.get("allow_experience", True):
        errors.append("experience_not_allowed_in_slot")
    claims = getattr(turn, "experience_claims", [])
    if slot.get("require_each_reply") and not claims:
        errors.append("missing_experience_claim_span")
    claimed = set()
    for claim in claims:
        if (not claim.claim_text.strip() or claim.claim_text not in turn.body
                or claim.experience_id not in expected):
            errors.append("experience_claim_span_mismatch")
        card = cards.get(claim.experience_id, {})
        if (not card.get("evidence_ids") or
                set(claim.claim_evidence_ids) != set(card.get("evidence_ids", []))):
            errors.append("experience_claim_source_mismatch")
        claimed.add(claim.experience_id)
    if slot.get("require_each_reply"):
        if claimed != expected:
            errors.append("experience_claim_coverage_mismatch")
        for cid in expected:
            card = cards[cid]
            witnesses = card.get("source_witnesses", [])
            if (card.get("source_binding_verified") is not True or
                    {w.get("evidence_id") for w in witnesses} != set(card.get("evidence_ids", [])) or
                    any(not w.get("quote", "").strip() or not w.get("version_id") or
                        not w.get("text_sha256") or type(w.get("offset")) is not int or
                        type(w.get("end")) is not int or w["offset"] < 0 or w["end"] <= w["offset"]
                        for w in witnesses)):
                errors.append("unbound_experience_source")
    return errors
