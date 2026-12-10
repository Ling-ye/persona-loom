"""Bind reviewed utterances to their original time ranges and the frozen media bytes."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from persona_data.loom.contracts import CanonEvidence, EvidenceItem, InteractionFragment, Transform
from persona_data.loom.store import file_hash, write_json
from persona_data.models import canonical, digest

from .contracts import Strict
from .media_capture import Asset, Capture
from .media_subtitles import CHAT_MASK, audio_at, audio_support, caption_role, normalized
from .media_transcript import Draft, Interval, load_cross_draft


class AudienceAttribution(Strict):
    decision: Literal["confirmed", "inferred", "not_audience"]
    channel: Literal["danmaku", "marshmallow", "sc", "unknown"]
    intent: str = Field(min_length=1, description="简述消息表达的内容或请求。仅能推测来话时写明不确定处。")
    basis: str = Field(min_length=1, description="指出来话来源和哪句原答接住了它，记录渠道依据或配对歧义。")
    criterion: str = Field(default="", description="确认后填写能观察到的合格接法，允许多种措辞。")
    frame_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    region: tuple[float, float, float, float] | None = Field(default=None, description="观众消息区域的归一化左上、右下坐标。")

    @model_validator(mode="after")
    def check_evidence(self):
        if self.decision == "confirmed" and not self.criterion.strip():
            raise ValueError("已确认配对须提供可核对的接话标准。")
        if (self.frame_seconds is None) != (self.region is None):
            raise ValueError("原文画面须同时给出时刻与位置。")
        if self.region is not None:
            x1, y1, x2, y2 = self.region
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("观众原文区域须位于画面内。")
        return self


class Exchange(Strict):
    cue_kind: Literal["screen_chat", "host_readback", "context"]
    cue: str = Field(min_length=1)
    cue_time: Interval
    reply: str = Field(min_length=1)
    reply_time: Interval
    observation: str = Field(min_length=1)
    response_topics: list[str] = Field(default_factory=list, max_length=6)
    audience: AudienceAttribution | None = None

    @model_serializer(mode="wrap")
    def preserve_original_review(self, handler):
        data = handler(self)
        if self.audience is None:
            data.pop("audience", None)
        if not self.response_topics:
            data.pop("response_topics", None)
        return data

    @model_validator(mode="after")
    def check_turn(self):
        if self.cue_time.start > self.reply_time.start or self.cue_time.end > self.reply_time.end:
            raise ValueError("触发语必须先于回答或与回答起点重叠。")
        if self.audience:
            frame = self.audience.frame_seconds
            if frame is not None and not self.cue_time.start <= frame <= self.cue_time.end:
                raise ValueError("观众原文帧须落在触发语时间窗。")
            if self.audience.decision == "confirmed":
                if self.cue_kind == "context":
                    raise ValueError("场景描述不能确认为观众原话。")
                if self.cue_kind == "screen_chat" and frame is None:
                    raise ValueError("屏上来话须标记可回放的原文时刻与区域。")
        topics = [normalized(t) for t in self.response_topics]
        if (len(set(topics)) != len(topics)
                or any(len(t) < 2 or (t not in normalized(self.reply) and t not in normalized(self.cue)) for t in topics)):
            raise ValueError("接话话题必须是该触发语或原答中出现的至少两个字的不同短语。")
        return self


class MediaReview(Strict):
    draft_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    event: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    speaker: str = Field(min_length=1)
    speaker_basis: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    reviewer_type: Literal["agent", "human"]
    language: str = "zh"
    cross_transcript: Asset | None = None
    bottom_subtitles: Asset | None = None
    exchanges: list[Exchange] = Field(min_length=1)

    @model_serializer(mode="wrap")
    def preserve_existing_receipts(self, handler):
        data = handler(self)
        if self.cross_transcript is None:
            data.pop("cross_transcript", None)
        if self.bottom_subtitles is None:
            data.pop("bottom_subtitles", None)
        return data


def bound_subtitles(folder, review, video_hash):
    """Verify the optional lower-band OCR receipt against the video and transcript."""
    if review.bottom_subtitles is None:
        return []
    packet = json.loads(review.bottom_subtitles.resolve(folder).read_bytes())
    region = packet.get("region", [])
    if (not video_hash or packet.get("video_sha256") != video_hash
            or packet.get("draft_sha256") != review.draft_sha256
            or packet.get("policy") != "masked_subtitles_v3"
            or packet.get("masked_top_left") != list(CHAT_MASK)
            or not isinstance(region, list) or len(region) != 4
            or not all(type(n) in (int, float) for n in region)
            or not 0 <= region[0] < region[2] <= 1
            or not CHAT_MASK[3] <= region[1] < region[3] <= 1):
        raise ValueError("底部字幕回执与音视频、转写版本或观众弹幕遮罩不符。")
    return packet["rows"]


class MediaFiles(Strict):
    capture: Asset
    draft: Asset
    review: Asset


def verify_media_partitions(documents, partitions):
    """Keep all excerpts of a broadcast or recording in one split across revisions."""
    seen = {}
    for doc in documents:
        if not doc.get("media_event"):
            continue
        split = doc.get("source_split") or partitions.get(doc["group"])
        if split:
            if partitions.get(doc["group"], split) != split:
                raise ValueError("直播资料与已冻结的来源分区不一致。")
            for key in (doc["media_event"], doc["media_audio_sha256"]):
                if seen.setdefault(key, split) != split:
                    raise ValueError("同场直播或同一音轨的切片分区不一致。")


def check_media(folder, files):
    receipt = files.capture.resolve(folder)
    draft_path = files.draft.resolve(folder)
    review = MediaReview.model_validate_json(files.review.resolve(folder).read_bytes())
    source = Capture.model_validate_json(receipt.read_bytes())
    draft = Draft.model_validate_json(draft_path.read_bytes())
    source.audio.resolve(receipt.parent)
    if source.video and source.video != source.audio:
        source.video.resolve(receipt.parent)
    if files.capture.sha256 != draft.capture_sha256 or files.draft.sha256 != review.draft_sha256:
        raise ValueError("核验记录与采集或转写版本不符。")
    bound_subtitles(folder, review, source.video.sha256 if source.video else None)
    second = None
    if review.cross_transcript:
        second = load_cross_draft(review.cross_transcript.resolve(folder), draft, files.draft.sha256)
    for item in review.exchanges:
        if item.cue_kind == "screen_chat" and not source.video:
            raise ValueError("屏上弹幕必须有可核验画面。")
        for span in (item.cue_time, item.reply_time):
            covered = span.start
            for seg in draft.segments:
                if seg.end <= covered:
                    continue
                if seg.start > covered + 0.01:
                    break
                covered = seg.end
                if covered >= span.end:
                    break
            if covered + 0.01 < span.end:
                raise ValueError("互动时间区间不在已转写媒体内。")
        if caption_role(item.reply) != "speaker_unverified":
            raise ValueError("读弹幕标记或编辑注释不能当作主播回答。")
        spoken = audio_at(draft, item.reply_time.start, item.reply_time.end)
        if audio_support(item.reply, spoken) < 0.65:
            raise ValueError("主播回话在对应音轨中匹配不足，请复核字幕位置、说话人和时间段。")
        if (
            second
            and audio_support(item.reply, audio_at(second, item.reply_time.start, item.reply_time.end)) < 0.8
        ):
            raise ValueError("主播回话与所附独立转写匹配不足，请缩小时间窗并复核原音。")
        if second and item.cue_kind == "host_readback":
            heard = (audio_at(asr, item.cue_time.start, item.cue_time.end) for asr in (draft, second))
            if max(audio_support(item.cue, text) for text in heard) < 0.65:
                raise ValueError("主播读出的触发语与该时段两份转写均不符，请复核原音或改为场景描述。")
        if item.cue_kind == "host_readback" and item.cue_time.end > item.reply_time.start:
            cue, reply = normalized(item.cue), normalized(item.reply)
            orders = []
            for asr in (draft, second):
                if not asr:
                    continue
                spoken = normalized(audio_at(asr, item.cue_time.start, item.reply_time.end))
                if cue and reply and cue in spoken and reply in spoken:
                    orders.append(reply in spoken.partition(cue)[2])
            if orders and not any(orders):
                raise ValueError("同一时窗内的转写未能先定位主播读句再定位回答，请检查两者是否颠倒或重复使用同一发言。")
    return source, review


def render_review(review):
    parts, located = [], []
    labels = {"screen_chat": "屏上原弹幕", "host_readback": "主播读出", "context": "场景描述"}
    end = 0
    for item in review.exchanges:
        label = labels[item.cue_kind]
        if item.cue_kind == "screen_chat" and item.audience:
            label = {"marshmallow": "屏上棉花糖原文", "sc": "屏上SC原文",
                     "danmaku": "屏上弹幕原文", "unknown": "屏上消息原文"}[item.audience.channel]
        head = f"[{item.cue_time.start:.2f}–{item.cue_time.end:.2f}s] {label}：{item.cue}\n"
        head += f"[{item.reply_time.start:.2f}–{item.reply_time.end:.2f}s] {review.speaker}："
        parts.append(head + item.reply + "\n")
        start = end + len(head)
        located.append((start, item))
        end = start + len(item.reply) + 1
    return "".join(parts), located


def seal(directory, review_path, *, bottom_subtitles=None):
    from .source_manifest import Excerpt, Snapshot, SourceManifest

    folder = Path(directory).resolve()

    def asset(path):
        return Asset(file=str(path.resolve().relative_to(folder)), sha256=file_hash(path))

    files = MediaFiles(
        capture=asset(folder / "capture.json"),
        draft=asset(folder / "draft.json"),
        review=asset(Path(review_path)),
    )
    working_review = MediaReview.model_validate_json(files.review.resolve(folder).read_bytes())
    subtitles = asset(Path(bottom_subtitles)) if bottom_subtitles is not None else working_review.bottom_subtitles
    if subtitles is not None:
        content = subtitles.resolve(folder).read_bytes()
        pinned = Asset(file=f"bottom-subtitles-{subtitles.sha256}.json", sha256=subtitles.sha256)
        if not (folder / pinned.file).exists():
            (folder / pinned.file).write_bytes(content)
        pinned.resolve(folder)
        updated = working_review.model_copy(update={"bottom_subtitles": pinned})
        data = updated.model_dump_json(indent=2).encode("utf-8")
        checksum = hashlib.sha256(data).hexdigest()
        files.review = Asset(file=f"review-{checksum}.json", sha256=checksum)
        if not (folder / files.review.file).exists():
            (folder / files.review.file).write_bytes(data)
    source, review = check_media(folder, files)
    # Freeze the exact metadata alongside the tracks. A later correction can keep using
    # review.json as its working copy without invalidating an earlier source manifest.
    for field in ("capture", "draft", "review"):
        original = getattr(files, field)
        frozen = folder / f"{field}-{original.sha256}.json"
        if not frozen.exists():
            frozen.write_bytes(original.resolve(folder).read_bytes())
        setattr(files, field, Asset(file=frozen.name, sha256=original.sha256))
    check_media(folder, files)
    text, located = render_review(review)
    stem = "verified-" + files.review.sha256[:16]
    txt = folder / (stem + ".txt")
    txt.write_bytes(text.encode("utf-8"))
    snapshot = Snapshot(
        url=source.url,
        title=source.title,
        text_file=txt.name,
        text_sha256=file_hash(txt),
        split=review.split,
        media=files,
        windows=[Excerpt(start=start, end=start + len(item.reply)) for start, item in located],
    )
    path = folder / ("verified-" + digest(snapshot.model_dump(mode="json"))[:24] + ".sources.json")
    write_json(path, SourceManifest(format="persona-sources/1", documents=[snapshot]))
    return path


def bind_snapshot(manifest, snap, text):
    source, review = check_media(manifest.parent, snap.media)
    rendered, located = render_review(review)
    if (
        rendered != text
        or source.url != snap.url
        or source.title != snap.title
        or review.split != snap.split
        or [(w.start, w.end) for w in snap.windows] != [(i, i + len(x.reply)) for i, x in located]
    ):
        raise ValueError("清单原文、时间窗或分区与已核验互动不符。")
    return {
        "media_review": review.model_dump(),
        "media_files": snap.media.model_dump(),
        "media_audio_sha256": source.audio.sha256,
        "media_event": digest(["broadcast", review.event]),
        "media_origin": str(manifest.resolve()),
    }


def media_evidence(doc, text, character, split):
    review = MediaReview.model_validate(doc["media_review"])
    names = {s.strip().casefold() for s in [character["name"], *character.get("aliases", [])]}
    if review.speaker.strip().casefold() not in names:
        raise ValueError("核验记录的说话人与当前角色不匹配。")
    evidence, interactions = [], []
    for start, item in render_review(review)[1]:
        if item.audience and item.audience.decision != "confirmed":
            continue
        end = start + len(item.reply)
        uid = digest([doc["id"], start, end, item.cue_kind])
        time = f"{item.reply_time.start:.2f}–{item.reply_time.end:.2f}s"
        review_note = f"{review.reviewer} · {review.speaker_basis} · {item.observation}"
        lineage = [Transform(operation="original", parent_ids=[], actor="verified_media")]
        exact = item.cue if item.cue_kind == "screen_chat" else None
        evidence.append(
            EvidenceItem(
                id=uid,
                document_id=doc["id"],
                version_id=doc["group"],
                source_sha256=doc["text_sha256"],
                source_ids=[doc["id"]],
                url=doc["url"],
                source_type="reviewed_clip",
                quote=item.reply,
                meaning=item.observation,
                language=review.language,
                speaker=review.speaker,
                attribution="first_person",
                start=start,
                end=end,
                context_before=text[max(0, start - 300) : start],
                context_after="",
                preceding_question=exact,
                addressee_quote=exact,
                time_locator=time,
                auto_captions=True,
                uses=["expression", "reaction"],
                status="eligible",
                agent_verification=review_note if review.reviewer_type == "agent" else None,
                human_verification=review_note if review.reviewer_type == "human" else None,
                canon=CanonEvidence(
                    character_id=digest([character["name"], character["world"]])[:24],
                    scene_id=doc["id"],
                    branch_id="source",
                    knowledge_status="explicitly_known",
                    known_from=[uid],
                    access_reason=review.speaker_basis,
                    source_line=text[:start].count("\n") + 1,
                ),
                fact_topic="情境反应",
                response_topics=item.response_topics,
                group_ids=[doc["group"]],
                split=split,
                lineage=lineage,
                limitations=[f"cue_kind={item.cue_kind}", "只佐证本次回应的表达。"],
            )
        )
        interactions.append(
            InteractionFragment(
                id=digest(["interaction", uid]),
                evidence_id=uid,
                question=exact,
                reply=item.reply,
                before=item.cue,
                after="",
                speaker=review.speaker,
                occasion=item.cue_kind,
                locator=time,
                question_origin="source_field" if exact else "missing",
                lineage=lineage,
            )
        )
    return evidence, interactions


def verify_stored_media(store):
    """Recheck original tracks and reproduce each eligible span before legacy pilot selection."""
    from .source_manifest import load_snapshots, verified_bytes

    verified = {}
    for receipt in store.objects("reviewed_media"):
        manifest = Path(receipt["manifest"])
        if file_hash(manifest) != receipt["manifest_sha256"]:
            raise ValueError("直播核验来源清单指纹不符。")
        matching = [s for s in load_snapshots(manifest) if s.media and canonical(s.url) == canonical(receipt["url"])
                    and (not receipt.get("review_sha256") or s.media.review.sha256 == receipt["review_sha256"])]
        if len(matching) != 1:
            raise ValueError("直播核验来源没有匹配的媒体记录。")
        snap, = matching
        text = verified_bytes(manifest, snap.text_file, snap.text_sha256).decode("utf-8")
        doc = {
            **bind_snapshot(manifest, snap, text),
            "text_sha256": snap.text_sha256,
            "url": receipt["url"],
            "id": receipt["document"],
            "group": receipt["version"],
        }
        evidence, _ = media_evidence(doc, text, receipt["character"], snap.split)
        for item in evidence:
            saved = EvidenceItem.model_validate(store.get("evidence", item.id))
            if saved != item:
                raise ValueError("库内直播证据与已核验时间段不符。")
            verified[item.id] = item
    return verified


def register_reviewed(work, role, manifest):
    """Make a sealed clip immediately inspectable in the role's source library."""
    from persona_data.models import now

    from .source_manifest import capture_snapshot, load_snapshots

    (source,) = load_snapshots(manifest)
    profile = work.catalog.role(role)
    revision = "pack-media-" + digest([role, file_hash(manifest)])
    parent = work.store.home / "source-packs"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / revision
    with TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "snapshot"
        (doc,) = capture_snapshot(stage, manifest, source)["documents"]
        text = (stage / doc["text_file"]).read_text(encoding="utf-8")
        evidence, _ = media_evidence(doc, text, profile, source.split)
        report = {
            "documents": [doc],
            "evidence": [e.model_dump(mode="json") for e in evidence],
            "ready": True,
        }
        write_json(stage / "research.json", report)
        expected = file_hash(stage / "research.json")
        if not final.exists():
            try:
                stage.rename(final)
            except OSError:
                if not final.is_dir():
                    raise
        if expected != file_hash(final / "research.json"):
            raise ValueError("已登记的媒体资料快照指纹不符。")
    library = work.workspace.sources
    entry = library.register(role, "file", str(manifest.resolve()), source.title)
    library.index(role, revision, now(), [entry], report, revision, report_hash=expected)
    return entry
