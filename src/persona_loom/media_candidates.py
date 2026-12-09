"""Locate possible chat/reply pairs in timed ASR for a separate audiovisual review."""

import json
import re
from itertools import product
from math import ceil
from pathlib import Path

from pydantic import Field

from persona_data.loom.store import file_hash, write_json
from persona_data.models import digest

from .contracts import Strict
from .media_capture import Capture
from .media_subtitles import BOTTOM_BAND, CHAT_MASK, audio_at, audio_support, normalized, subtitle_band
from .media_transcript import Draft, load_cross_draft


class SuggestedPair(Strict):
    cue_segment: int = Field(ge=0)
    cue_quote: str = Field(min_length=1)
    reply_segment: int = Field(ge=0)
    reply_end_segment: int | None = Field(default=None, ge=0)
    reply_quote: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class Suggestions(Strict):
    pairs: list[SuggestedPair]


class SegmentSplit(Strict):
    boundary: int | None = Field(description="所选分界编号。没有完整来回时填 null。")
    reason: str = Field(min_length=1)


MAX_REPLY_SEGMENTS = 4


def locate_reply(pair, chunk):
    start = pair.reply_segment
    end = start if pair.reply_end_segment is None else pair.reply_end_segment
    cue = pair.cue_segment
    if any(i not in chunk for i in (cue, start, end)) or not cue <= start <= cue + 2:
        return None
    if pair.cue_quote not in chunk[cue].text:
        return None
    first = chunk[start].text
    if cue == start:
        first = first.partition(pair.cue_quote)[2]
    if end == start:
        return end if pair.reply_quote in first else None
    if not start < end < start + MAX_REPLY_SEGMENTS:
        return None
    for i in range(start + 1, end + 1):
        if i not in chunk or abs(chunk[i].start - chunk[i-1].end) > 0.01:
            return None
    # Only ASR punctuation and spacing at segment boundaries may vary.
    # All intervening speech, including short fillers, has to appear in order.
    options = []
    for segment in [first, *(chunk[i].text.lstrip() for i in range(start + 1, end))]:
        endings = {segment.rstrip(), segment.rstrip("，。！？；、,.!?; ")}
        options.append([(body, separator) for body in endings for separator in ("", " ")])
    right = chunk[end].text.lstrip()
    for pieces in product(*options):
        head = "".join(body + separator for body, separator in pieces)
        first_length = len(pieces[0][0])
        earliest = max(0, len(head) + 1 - len(pair.reply_quote))
        pos = (head + right).find(pair.reply_quote, earliest)
        if 0 <= pos < first_length:
            return end
    return None


def inspect_frame(video, seconds, destination, region=BOTTOM_BAND, *, audience=False):
    import av

    with av.open(str(video)) as container:
        start = (container.start_time or 0) / av.time_base
        target = start + seconds
        container.seek(int(target * av.time_base), backward=True)
        for frame in container.decode(video=0):
            if frame.time is not None and float(frame.time) >= target:
                picture = frame.to_image()
                if audience:
                    width, height = picture.size
                    x1, y1, x2, y2 = region
                    box = (int(x1 * width), int(y1 * height), ceil(x2 * width), ceil(y2 * height))
                    picture.crop(box).save(destination)
                else:
                    subtitle_band(picture, region).save(destination, quality=92)
                return True
    return False


def separate_readbacks(pairs, chunk, rows, timed, second, backend, speaker):
    """Recheck a cross-segment nomination that could contain two whole exchanges."""
    if not second or not timed:
        return pairs
    by_id = {row["id"]: row for row in rows}
    inspected = {}
    kept = []
    for pair in pairs:
        a, b = pair.cue_segment, pair.reply_segment
        if b != a + 1 or (pair.reply_end_segment not in (None, b)) or a not in chunk or b not in chunk:
            kept.append(pair)
            continue
        if any(len(normalized(quote)) < 0.75 * len(normalized(chunk[i].text))
               for i, quote in ((a, pair.cue_quote), (b, pair.reply_quote))):
            kept.append(pair)
            continue
        windows = {}
        for i in (a, b):
            windows[i] = [r for r in timed if chunk[i].start <= r["seconds"] < chunk[i].end
                          and r.get("audio_similarity", 0) >= 0.8 and len(normalized(r["ocr"])) >= 4]
        if any(len({normalized(r["ocr"]) for r in captions}) < 2 for captions in windows.values()):
            kept.append(pair)
            continue
        for i in (a, b):
            if i in inspected:
                continue
            utterance = chunk[i].text
            cuts = [m.end() for m in re.finditer(r"[，,。！？!?；;]+", utterance)]
            choices = [(utterance[:pos].strip(), utterance[pos:].strip()) for pos in cuts
                       if min(len(normalized(utterance[:pos])), len(normalized(utterance[pos:]))) >= 4]
            inspected[i] = []
            if not choices:
                continue
            prompt = (
                "以下选项是同一小段真实音轨的不同分法。判断主播是否先念对方整句话，随即切回自己回应。"
                "挑一个分界：左边全是被回应的来话，右边从主播第一次接话保留到结尾。"
                "她在反驳后补理由、在惊叹后下结论，都属于同一回应。不要把答句的一半放进来话。"
                "用两份转写与按时间排列的下方字幕核对。若是独白、对白归属不清、右边换了话题，或没有合适的分法，填 null。\n"
            )
            options = [{"编号": n, "来话": cue, "回应": reply} for n, (cue, reply) in enumerate(choices)]
            split = backend.generate(prompt + json.dumps(
                {"待核对主播": speaker, "本段": by_id[i], "下方字幕": windows[i], "选项": options},
                ensure_ascii=False), SegmentSplit)
            if split.boundary is None or not 0 <= split.boundary < len(choices):
                continue
            cue, reply = choices[split.boundary]
            if all(audio_support(q, by_id[i]["independent_asr"]) >= 0.8 for q in (cue, reply)):
                inspected[i].append(SuggestedPair(cue_segment=i, cue_quote=cue, reply_segment=i,
                                                 reply_quote=reply, reason=split.reason))
                if split.boundary:
                    earlier, longer = choices[split.boundary-1]
                    disputed = normalized(cue[len(earlier):])
                    # A complete separate subtitle between adjacent cuts can belong to
                    # either side. Retain that alternative for the independent reviewer.
                    if len(disputed) >= 4 and any(normalized(r["ocr"]) == disputed for r in windows[i]):
                        if all(audio_support(q, by_id[i]["independent_asr"]) >= 0.8 for q in (earlier, longer)):
                            inspected[i].append(SuggestedPair(
                                cue_segment=i, cue_quote=earlier, reply_segment=i, reply_quote=longer,
                                reason="两处分界之间的一整条底部字幕可单独定位，请回听它是读句末尾还是主播接话的开头。"))
        # Only two separately located exchanges justify dropping the original nomination.
        if not inspected[a] or not inspected[b]:
            kept.append(pair)
    return kept + [pair for found in inspected.values() for pair in found]


def suggest(directory, speaker, backend, *, frames=True, use_captions=True, cross_transcript=None):
    directory = Path(directory)
    receipt = directory / "capture.json"
    capture = Capture.model_validate_json(receipt.read_bytes())
    capture.audio.resolve(directory)
    video = capture.video.resolve(directory) if frames and capture.video else None
    draft_path = directory / "draft.json"
    draft = Draft.model_validate_json(draft_path.read_bytes())
    if draft.capture_sha256 != file_hash(receipt):
        raise ValueError("转写与媒体采集版本不匹配。")
    second = load_cross_draft(cross_transcript, draft, file_hash(draft_path)) if cross_transcript else None
    caption_file = directory / "captions.json"
    if not caption_file.is_file():
        caption_file = directory / "caption-audit.json"
    captions = []
    region = BOTTOM_BAND
    if use_captions and caption_file.is_file():
        embedded = json.loads(caption_file.read_bytes())
        if embedded.get("masked_top_left") != list(CHAT_MASK):
            raise ValueError("字幕未记录左上弹幕遮罩，请重新运行 media subtitles。")
        if (
            not capture.video
            or embedded["draft_sha256"] != file_hash(draft_path)
            or embedded["video_sha256"] != capture.video.sha256
        ):
            raise ValueError("底部字幕与当前媒体或转写版本不符。")
        captions = embedded["rows"]
        region = tuple(embedded.get("region", BOTTOM_BAND))
    picks = {}
    rejected = 0
    frame_binding = {"region": region, "masked_top_left": CHAT_MASK,
                     "video_sha256": capture.video.sha256 if video else None, "policy": "masked-review-frames/2"}
    proof = directory / ("review-frames-" + digest(frame_binding)[:16])
    if video:
        proof.mkdir(exist_ok=True)
    for offset in range(0, len(draft.segments), 24):
        first = max(0, offset - (2 + MAX_REPLY_SEGMENTS - 1))
        chunk = {i: s for i, s in enumerate(draft.segments[first : offset + 24], first)}
        prompt = (
            "从带段号的语音识别草稿中找可能的‘主播读出或转述输入，再直接回应’。仅供回放核验；"
            "不推断屏上原弹幕或确定说话人。cue_quote 从对应段逐字摘取。reply_quote 须是主播的一段连续原话。"
            f"若同一句回应跨段，可从 reply_segment 连续摘到 reply_end_segment，至多{MAX_REPLY_SEGMENTS}段，保留中间所有词。"
            "遇到重复或反问，核对主播紧接着是否改口、补理由、把话落回某个具体人或事。"
            "若这些话仍在回答同一条来话，尽量保留可连续定位的完整接法；若她就此收住，按原话结束。"
            "单段回答将 reply_end_segment 设为该段号。遇到插话、换人或另一条弹幕就停止。"
            "独白、唱歌、转述他人整段对话、听不清的段落或只有提问没有回话均应略过。"
            "主播已经在回答时追加的反问仍是主播的话。遇到先读观众来话、再好奇反问、最后自己解释的结构，"
            "把前面的观众来话作为触发语；无法找到前面的来话时略过。"
            "同段时必须先触发后回答。底部字幕若带读弹幕标记，只可佐证触发语。"
            "下方字幕只覆盖列出的采样时刻，可能带剪辑注释，最终回答须出现在音轨中。不能判断时返回空列表。\n"
            "主播在看动画、游戏或其他视频时，画中节目的台词、配音和翻译字幕可能同时出现在底部；"
            "须能区分本人接话和节目角色对白，无法区分的片段跳过。\n"
        )
        rows = [{"id": i, **s.model_dump()} for i, s in chunk.items()]
        if second:
            prompt += "每段的 independent_asr 来自同一音轨的另一个模型，用于辨认错听。引文必须能定位于首轮 text。\n"
            for row in rows:
                row["independent_asr"] = audio_at(second, row["start"], row["end"])
        timed = [r for r in captions if chunk[first].start <= r["seconds"] < chunk[max(chunk)].end]
        result = backend.generate(
            prompt + json.dumps({"待核对主播": speaker, "转写": rows, "下方字幕": timed}, ensure_ascii=False),
            Suggestions,
        )
        for pair in separate_readbacks(result.pairs, chunk, rows, timed, second, backend, speaker):
            a, b = pair.cue_segment, pair.reply_segment
            end = locate_reply(pair, chunk)
            if end is None or (
                second and audio_support(pair.reply_quote, audio_at(second, chunk[b].start, chunk[end].end)) < 0.8
            ):
                rejected += 1
                continue
            key = (a, pair.cue_quote, b, end, pair.reply_quote)
            if key in picks:
                continue
            pictures = []
            if video:
                for i in sorted({a, b, end}):
                    for frac in (0.2, 0.6):
                        t = chunk[i].start + (chunk[i].end - chunk[i].start) * frac
                        target = proof / f"{t:.3f}.jpg"
                        if target.exists() or inspect_frame(video, t, target, region):
                            pictures.append(str(target.relative_to(directory)))
            picks[key] = {
                **pair.model_dump(exclude_none=True),
                "window": {"start": chunk[a].start, "end": chunk[end].end},
                "frames": pictures,
            }
    path = directory / "suggestions.json"
    write_json(
        path,
        {
            "status": "needs_review",
            "speaker_to_verify": speaker,
            "draft_sha256": file_hash(draft_path),
            "capture_sha256": draft.capture_sha256,
            "cross_transcript_sha256": file_hash(cross_transcript) if cross_transcript else None,
            "caption_region": region,
            "review_frame_binding": frame_binding,
            "captions_sha256": file_hash(caption_file) if use_captions and caption_file.is_file() else None,
            "reviewer_model": backend.identity,
            "rejected_unlocated": rejected,
            "candidates": list(picks.values()),
        },
    )
    return path
