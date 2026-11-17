"""Public transcript capture, exact-span candidates, and human source receipts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlparse

from pydantic import Field, model_validator

from ..models import StrictModel, digest
from .contracts import EvidenceItem, InteractionFragment, PersonaEntry, PersonaSpec, Transform
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


def video_id(url):
    parsed = urlparse(url)
    if parsed.hostname == "youtu.be":
        value = parsed.path.strip("/")
    elif parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        value = parse_qs(parsed.query).get("v", [""])[0] or parsed.path.rstrip("/").split("/")[-1]
    else:
        raise ValueError("Expected a public YouTube video URL")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        raise ValueError("Invalid video ID")
    return value


class SourceSeed(StrictModel):
    url: str
    discovery_url: str
    title: str
    split: Literal["train", "validation"]
    event_group: str
    public: Literal[True]

    @model_validator(mode="after")
    def valid(self):
        video_id(self.url)
        if urlparse(self.discovery_url).hostname not in {
            "radio.kamitsubaki.jp", "kamitsubaki.jp", "isekaijoucho.kamitsubaki.jp",
            "www.youtube.com", "youtube.com",
        }:
            raise ValueError("Source discovery must be traceable to an official page/channel")
        return self


class ClipSelection(StrictModel):
    reply_start: int = Field(ge=0)
    reply_end: int = Field(ge=0)
    question_start: int | None
    question_end: int | None
    speaker: str | None
    translation_zh: str
    situation: str


class ClipBatch(StrictModel):
    clips: list[ClipSelection]


class SourceCandidate(StrictModel):
    id: str
    capture_id: str
    source_sha256: str
    document_id: str
    url: str
    title: str
    split: Literal["train", "validation"]
    event_group: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    reply_start: int = Field(ge=0)
    reply_end: int = Field(gt=0)
    question_start: int | None
    question_end: int | None
    question: str | None
    reply: str = Field(min_length=1)
    before: str
    after: str
    speaker: str | None
    translation_zh: str
    situation: str
    auto_captions: bool
    teacher_call_id: str


def collect_sources(store, manifest):
    import httpx
    import requests
    from youtube_transcript_api import YouTubeTranscriptApi

    class TimedSession(requests.Session):
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", 30)
            return super().request(*args, **kwargs)

    seeds = [SourceSeed.model_validate(r) for r in read_rows(manifest)]
    identities = {}
    for seed in seeds:
        for group in (video_id(seed.url), seed.event_group):
            if identities.setdefault(group, seed.split) != seed.split:
                raise ValueError("A source/event cannot cross splits")
    captured, failed = [], []
    for seed in seeds:
        ident = video_id(seed.url)
        def fetch():
            with httpx.Client(timeout=30, follow_redirects=True) as client:
                response = client.get("https://www.youtube.com/oembed",
                                      params={"url": seed.url, "format": "json"})
                response.raise_for_status()
                metadata = response.json()
                if metadata.get("author_url", "").rstrip("/") not in {
                    "https://www.youtube.com/@isekaijoucho_sub", "https://www.youtube.com/@isekaijoucho",
                    "https://www.youtube.com/@harusaruhi_club",
                }:
                    raise ValueError("Uploader has not been verified as an official source")
                metadata_record = {"video_id": ident, "seed": seed.model_dump(), "metadata": metadata}
                store.put("source_metadata", digest(metadata_record), metadata_record)
            with TimedSession() as session:
                tracks = list(YouTubeTranscriptApi(http_client=session).list(ident))
                tracks = sorted([t for t in tracks if t.language_code.split("-")[0] == "ja"],
                                key=lambda t: t.is_generated)
                if not tracks:
                    raise ValueError("No Japanese transcript available")
                track = tracks[0]
                snippets = track.fetch().to_raw_data()
            # Canonical text is a transparent concatenation, never model-reconstructed.
            text = "\n".join(s["text"] for s in snippets)
            result = {"seed": seed.model_dump(), "metadata": metadata, "snippets": snippets,
                      "text": text, "source_sha256": digest(text), "auto_captions": track.is_generated,
                      "language": track.language_code, "video_id": ident}
            result["id"] = "capture-" + digest(result)
            store.put("source_capture", result["id"], result)
            write_json(store.root / "sources" / (result["id"] + ".json"), result)
            return result
        try:
            result = store.stage("capture", seed.model_dump(), fetch)
            captured.append(result["id"])
        except Exception as exc:
            failure = {"video_id": ident, "seed": seed.model_dump(),
                       "error_type": type(exc).__name__, "reason": str(exc)[:1200]}
            store.put("source_failure", digest(failure), failure)
            failed.append(failure)
        print(f"sources: {len(captured)} captured, {len(failed)} unavailable", flush=True)
    report = {"captured": captured, "failures": failed, "candidate_clips": 0,
              "human_confirmed": 0, "status": "captured" if captured else "source_gap"}
    write_json(store.root / "source-collection-report.json", report)
    return report


def candidate_from_selection(capture, selection, call_id):
    """Only exact source indices may define Japanese quotes and questions."""
    parts = capture["snippets"]
    a, b = selection.reply_start, selection.reply_end
    if not 0 <= a <= b < len(parts):
        raise ValueError("Reply indices outside transcript")
    if (selection.question_start is None) != (selection.question_end is None):
        raise ValueError("Question needs both bounds")
    qa, qb = selection.question_start, selection.question_end
    if qa is not None and not 0 <= qa <= qb < a:
        raise ValueError("Question must precede reply")
    offsets, cursor = [], 0
    for part in parts:
        offsets.append(cursor)
        cursor += len(part["text"]) + 1
    start, end = offsets[a], offsets[b] + len(parts[b]["text"])
    seconds = parts[a]["start"]
    stop = parts[b]["start"] + parts[b]["duration"]
    if stop <= seconds or stop - seconds > 180:
        raise ValueError("Candidate must be a positive clip of at most 180 seconds")
    qstart, qend = (offsets[qa], offsets[qb] + len(parts[qb]["text"])) if qa is not None else (None, None)
    text = capture["text"]
    seed = capture["seed"]
    value = dict(capture_id=capture["id"], source_sha256=capture["source_sha256"],
                 document_id="youtube:" + capture["video_id"], url=seed["url"], title=seed["title"],
                 split=seed["split"], event_group=seed["event_group"], start_seconds=seconds, end_seconds=stop,
                 reply_start=start, reply_end=end, question_start=qstart, question_end=qend,
                 question=text[qstart:qend] if qstart is not None else None, reply=text[start:end],
                 before=text[max(0, start - 1000):start], after=text[end:end + 600],
                 speaker=selection.speaker, translation_zh=selection.translation_zh,
                 situation=selection.situation, auto_captions=capture["auto_captions"], teacher_call_id=call_id)
    return SourceCandidate(id="clip-" + digest(value), **value)


def select_candidates(store, teacher, per_source=0):
    if per_source < 0:
        raise ValueError("per_source must be nonnegative; zero selects pilot quotas (5 train / 2 validation)")
    candidates = []
    for capture in store.objects("source_capture"):
        chosen = []
        limit = per_source or (5 if capture["seed"]["split"] == "train" else 2)
        # Bounded adjacent windows preserve source indices and keep teacher input tractable.
        parts = capture["snippets"]
        for start in range(0, len(parts), 160):
            if len(chosen) >= limit:
                break
            window = [{"index": i, **p} for i, p in enumerate(parts) if start <= i < start + 180]
            batch, call_id, _ = teacher.call("source_clip_selection",
                "从逐字字幕中选择ヰ世界情緒本人的自然互动片段：问答、回应来信、纠正、轻松分享或合作交流。"
                "只给原字幕行编号（包含起止行），不重写日文。相邻行应是同一个人的完整回复。"
                "前置问题无法在字幕中确认时，question_start/question_end 都为 null。"
                "说话人不确定时 speaker 为 null；歌词、角色台词和其他嘉宾的话不作为她的回复。"
                "目标回复至少 20 个日文字符，优先 10–90 秒的完整回应；不要只选‘是的’等无实质内容的短答。"
                "中文参考译文须逐句保留原发言人称、语气和信息，不能改成‘她说/她认为’的旁白摘要。"
                "问题的结束行必须严格早于回复的开始行。提供情境；最多 requested 条，找不到就返回空列表。",
                {"source_id": capture["id"], "title": capture["seed"]["title"],
                 "auto_captions": capture["auto_captions"], "requested": limit - len(chosen),
                 "lines": window}, ClipBatch)
            allowed = {p["index"] for p in window}
            for selection in batch.clips:
                indices = [selection.reply_start, selection.reply_end]
                indices += [i for i in (selection.question_start, selection.question_end) if i is not None]
                try:
                    if any(i not in allowed for i in indices):
                        raise ValueError("Selection escaped the supplied transcript window")
                    candidate = candidate_from_selection(capture, selection, call_id)
                    if len(candidate.reply.replace("\n", "").strip()) < 20:
                        raise ValueError("Too little response content for contextual interaction learning")
                except ValueError as exc:
                    rejected = {"capture_id": capture["id"], "selection": selection.model_dump(),
                                "reason": str(exc), "call_id": call_id}
                    store.put("source_selection_rejection", digest(rejected), rejected)
                    continue
                if any(max(candidate.reply_start, p.reply_start) < min(candidate.reply_end, p.reply_end) for p in chosen):
                    continue
                if len(chosen) >= limit:
                    break
                store.put("source_candidate", candidate.id, candidate)
                chosen.append(candidate)
        candidates.extend(chosen)
    write_rows(store.root / "source-candidates.jsonl", candidates)
    return {"candidates": len(candidates), "sources": len({c.document_id for c in candidates}),
            "status": "awaiting_source_review"}


def verify_candidate(store, candidate):
    capture = store.get("source_capture", candidate.capture_id)
    text = capture["text"]
    if digest(text) != candidate.source_sha256 or capture["source_sha256"] != candidate.source_sha256:
        raise ValueError("Source capture hash mismatch")
    if text[candidate.reply_start:candidate.reply_end] != candidate.reply:
        raise ValueError("Candidate Japanese reply differs from captured source")
    if candidate.question is not None and (
        candidate.question_start is None or candidate.question_end is None
        or candidate.question_end > candidate.reply_start
        or text[candidate.question_start:candidate.question_end] != candidate.question
    ):
        raise ValueError("Candidate question differs from captured source")
    seed = capture["seed"]
    if any(getattr(candidate, k) != seed[k] for k in ("url", "split", "event_group", "title")):
        raise ValueError("Candidate source metadata changed")
    if candidate.document_id != "youtube:" + capture["video_id"]:
        raise ValueError("Candidate document identity changed")
    offsets, cursor = {}, 0
    for part in capture["snippets"]:
        offsets[cursor] = (cursor + len(part["text"]), part)
        cursor += len(part["text"]) + 1
    first = offsets.get(candidate.reply_start)
    last = next((p for end, p in offsets.values() if end == candidate.reply_end), None)
    if not first or not last or candidate.start_seconds != first[1]["start"] or (
        candidate.end_seconds != last["start"] + last["duration"]
    ):
        raise ValueError("Candidate time range does not match the captured transcript")
    return capture


def source_review(store, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Source review bundle is immutable")
    selection_file = store.root / "source-candidates.jsonl"
    selected = read_rows(selection_file) if selection_file.exists() else store.objects("source_candidate")
    rows = [SourceCandidate.model_validate(r) for r in selected]
    for row in rows:
        verify_candidate(store, row)
        if digest(store.get("source_candidate", row.id)) != digest(row.model_dump()):
            raise ValueError("Candidate selection file changed")
    output.mkdir(parents=True)
    write_rows(output / "source-clips.jsonl", rows)
    binding = {"kind": "source-review-v1", "clips_sha256": file_hash(output / "source-clips.jsonl"),
               "count": len(rows), "sources": len({r.document_id for r in rows})}
    write_json(output / "binding.json", binding)
    write_review_page(output / "review.html", "ヰ世界情緒 · 源片段确认",
                      [{"key": "source-clips", "title": "原文与说话人", "mode": "source",
                        "rows": [r.model_dump() for r in rows]}], binding)
    write_json(output / "gaps.json", {"required": 24, "candidate_count": len(rows),
               "confirmed_count": 0, "unavailable_sources": store.objects("source_failure")})
    return {**binding, "output": str(output), "status": "awaiting_source_review" if rows else "source_gap"}


def import_source_review(store, bundle, labels_path):
    bundle = Path(bundle)
    binding = json.loads((bundle / "binding.json").read_text(encoding="utf-8"))
    if file_hash(bundle / "source-clips.jsonl") != binding["clips_sha256"]:
        raise ValueError("Original source review bundle changed")
    originals = {r["id"]: r for r in read_rows(bundle / "source-clips.jsonl")}
    labels = read_rows(labels_path)
    if not labels or len(labels) != len(originals) or {r["id"] for r in labels} != set(originals):
        raise ValueError("Missing or duplicate source review labels")
    staged = []
    decisions = {r["candidate_id"]: r for r in store.objects("source_decision")}
    intervals = {}
    for item in store.objects("natural_evidence"):
        c = store.get("source_candidate", item["candidate_id"])
        intervals.setdefault(c["document_id"], []).append((c["id"], c["start_seconds"], c["end_seconds"]))
    for label in labels:
        original = originals[label["id"]]
        if any(label.get(k) != v for k, v in original.items()):
            raise ValueError("Human source label changed original candidate")
        if set(label) - set(original) - {
            "decision", "reason", "corrected_reply", "corrected_question", "corrected_speaker", "corrected_translation"
        }:
            raise ValueError("Unknown source label fields")
        if label.get("decision") not in {"accept", "reject", "revise"} or not label.get("reason", "").strip():
            raise ValueError("Every source decision needs an explicit human decision and reason")
        if label["id"] in decisions and decisions[label["id"]]["label_sha256"] != digest(label):
            raise ValueError("A previous human decision is immutable; create an explicit new candidate version")
        candidate = SourceCandidate.model_validate(original)
        capture = verify_candidate(store, candidate)
        if digest(store.get("source_candidate", candidate.id)) != digest(original):
            raise ValueError("Unknown or modified source candidate")
        corrected = label["decision"] == "revise"
        reply = label.get("corrected_reply", candidate.reply) if corrected else candidate.reply
        speaker = label.get("corrected_speaker", candidate.speaker) if corrected else candidate.speaker
        question = (label.get("corrected_question", candidate.question) or None) if corrected else candidate.question
        translation = label.get("corrected_translation", candidate.translation_zh) if corrected else candidate.translation_zh
        if label["decision"] != "reject":
            if (speaker != "ヰ世界情緒" or not isinstance(reply, str) or not reply.strip()
                    or not isinstance(translation, str) or not translation.strip()
                    or (question is not None and not isinstance(question, str))):
                raise ValueError("Accepted source must identify ヰ世界情緒 and contain a reply and translation")
            for ident, start, end in intervals.setdefault(candidate.document_id, []):
                if ident != candidate.id and max(start, candidate.start_seconds) < min(end, candidate.end_seconds):
                    raise ValueError("Overlapping candidates cannot be accepted as independent clips")
            intervals[candidate.document_id].append((candidate.id, candidate.start_seconds, candidate.end_seconds))
        staged.append((label, candidate, capture, reply, speaker, question, translation))
    results = []
    for label, c, capture, reply, speaker, question, translation in staged:
        receipt = {"candidate_id": c.id, "candidate_sha256": digest(c.model_dump()),
                   "label": label, "reviewer": "human"}
        receipt_id = "source-review-" + digest(receipt)
        store.put("source_review", receipt_id, receipt)
        store.put("source_decision", c.id, {"candidate_id": c.id, "label_sha256": digest(label),
                                          "review_id": receipt_id})
        provenance = {"review_id": receipt_id, "binding": binding, "labels_sha256": file_hash(labels_path)}
        store.put("source_label_import", digest(provenance), provenance)
        if label["decision"] == "reject":
            continue
        # A corrected transcript is a new version, with the untouched capture as parent.
        text = (question + "\n" if question else "") + reply
        start = len(text) - len(reply)
        version = "human-transcript-" + digest([receipt_id, text])
        store.put("source_transcript", version, {"id": version, "text": text, "source_sha256": digest(text),
                  "capture_id": capture["id"], "review_id": receipt_id, "url": c.url,
                  "start_seconds": c.start_seconds, "end_seconds": c.end_seconds})
        evidence = EvidenceItem(id="natural-" + digest([version, start]), document_id=c.document_id,
            version_id=version, source_sha256=digest(text), url=c.url, source_type="live",
            source_ids=["natural-reviewed-v2"], quote=reply, meaning=translation, speaker=speaker,
            attribution="first_person", start=start, end=len(text), context_before=question or c.before,
            context_after=c.after, preceding_question=question, time_locator=f"{c.start_seconds}:{c.end_seconds}",
            auto_captions=c.auto_captions, uses=["expression", "reaction"], status="eligible",
            human_verification=receipt_id, limitations=["仅适用于本段实际互动，不推定长期偏好"],
            group_ids=["document:" + c.document_id, "event:" + c.event_group], split=c.split,
            lineage=[Transform(operation="original", parent_ids=[capture["id"], receipt_id], actor="human-transcription")])
        interaction = InteractionFragment(id="interaction-" + evidence.id, evidence_id=evidence.id,
            question=question, reply=reply, before=question or c.before, after=c.after, speaker=speaker,
            occasion=c.title, locator=f"{c.url}#t={c.start_seconds},{c.end_seconds}",
            question_origin="source_field" if question else "missing", translation_zh=translation, lineage=evidence.lineage)
        store.put("evidence", evidence.id, evidence)
        store.put("interaction", interaction.id, interaction)
        store.put("natural_evidence", evidence.id, {"evidence_id": evidence.id, "interaction_id": interaction.id,
                  "candidate_id": c.id, "review_id": receipt_id, "capture_id": capture["id"]})
        results.append(evidence.id)
    return {"reviewed": len(labels), "accepted": len(results), "evidence_ids": results}


def build_source_persona(store, base_id):
    from .pilot import natural_evidence
    eligible = natural_evidence(store)
    if not eligible:
        raise ValueError("Confirm source clips before constructing the pilot persona")
    base = PersonaSpec.model_validate(store.get("persona", base_id))
    entries = list(base.entries)
    natural = [r for r in store.objects("natural_evidence") if r["evidence_id"] in eligible]
    for row in natural:
        e = store.get("evidence", row["evidence_id"])
        interaction = store.get("interaction", row["interaction_id"])
        entries.append(PersonaEntry(id="observed-" + e["id"], kind="reaction",
            statement="本段实际回应（仅作为表达示例）：" + e["quote"],
            situation=interaction["occasion"] + "；触发：" + (interaction["question"] or interaction["before"]),
            evidence_ids=[e["id"]], limitations="只支持此处有上下文的反应，不推广为稳定心理特征或私人经历"))
    fingerprint = digest([base.model_dump(), natural])
    persona = base.model_copy(update={"id": "isekaijoucho-pilot-v2-" + fingerprint[:12],
                                      "entries": entries, "evidence_snapshot": fingerprint})
    store.put("persona", persona.id, persona)
    return {"persona_id": persona.id, "natural_examples": len(natural), "sha256": digest(persona.model_dump())}
