"""Prepare source-reply examples from a sealed audiovisual review."""

import json

from pydantic import Field

from persona_data.loom.store import file_hash, write_json
from persona_data.models import digest

from .contracts import Strict
from .live_response import LIVE_REVIEW, LiveFinding, live_errors, remove_speaker_label
from .media_review import MediaReview, bind_snapshot
from .media_subtitles import audio_at, audio_support, normalized
from .media_transcript import Draft, load_cross_draft
from .question_quality import opening_errors
from .source_manifest import load_snapshots, verified_bytes


class AudienceLine(Strict):
    text: str = Field(min_length=1)


class PairReview(Strict):
    relevant_to_recorded_cue: bool
    works_as_standalone_dialogue: bool
    finding: LiveFinding


class TrainingPairReview(PairReview):
    answers_all_requests: bool = Field(description="原答实质承接这条用户消息要求完成的各项内容。")
    scene_supported: bool = Field(description="原答中关于当前观众、其他观众或正在发生的事有本条对话依据。")


def cue_origin(turn, primary=None, second=None):
    if turn.cue_kind == "screen_chat":
        return "screen_chat"
    if turn.cue_kind == "host_readback" and primary and second:
        transcripts = [audio_at(draft, turn.cue_time.start, turn.cue_time.end) for draft in (primary, second)]
        raw_cue = normalized(turn.cue)
        if (raw_cue and any(raw_cue in normalized(t) for t in transcripts)
                and all(audio_support(turn.cue, t) >= 0.8 for t in transcripts)):
            return "host_readback"
    return "simulated"


def readback_context(turn, primary, second):
    """Keep the two independent transcripts and their actual timestamp resolution."""
    start = max(0, turn.cue_time.start - 7)
    end = turn.reply_time.end + 4
    context = {"start": start, "end": end, "primary": audio_at(primary, start, end),
               "independent": audio_at(second, start, end),
               "overlapping_windows": turn.cue_time.end > turn.reply_time.start}
    cue, reply = normalized(turn.cue), normalized(turn.reply)
    order = {}
    for key, draft in (("primary", primary), ("independent", second)):
        window = normalized(audio_at(draft, turn.cue_time.start, turn.reply_time.end))
        # An ASR miss gives no exact ordering evidence. Preserve the excerpt for review.
        order[key] = (reply in window.partition(cue)[2]
                      if cue and reply and cue in window and reply in window else None)
    context["verbatim_cue_then_reply"] = order
    return context


def reply_window(turn, primary, second):
    return tuple(audio_at(draft, turn.reply_time.start, turn.reply_time.end) for draft in (primary, second))


def trailing_speech(reply, readings):
    """Find speech after a unique end of the reviewed reply in each aligned ASR window."""
    anchor = normalized(reply)[-7:]
    if len(anchor) < 4 or len(readings) != 2:
        return ()
    lines = [normalized(text) for text in readings]
    if any(text.count(anchor) != 1 for text in lines):
        return ()
    return tuple(text.partition(anchor)[2] for text in lines)


def prepare_pairs(manifest, directory, speaker, author, reviewer, aliases=(), *, use_readback=False, cue_variants=0,
                  only_readbacks=False):
    if type(cue_variants) is not int or cue_variants < 0:
        raise ValueError("拟写来话数量不能为负数。")
    if only_readbacks and cue_variants:
        raise ValueError("纯主播读句模式不能同时生成模拟来话。")
    use_readback = use_readback or only_readbacks
    snapshots = load_snapshots(manifest)
    rows = []
    excluded = []
    for snap in snapshots:
        if not snap.media:
            raise ValueError("原话配对需要已经核验的媒体清单。")
        text = verified_bytes(manifest, snap.text_file, snap.text_sha256).decode("utf-8")
        bound = bind_snapshot(manifest, snap, text)
        review = MediaReview.model_validate(bound["media_review"])
        if review.speaker.casefold().strip() != speaker.casefold().strip():
            raise ValueError("媒体核验记录的说话人与指定主播不一致。")
        captions = []
        if review.bottom_subtitles:
            # bind_snapshot already checked the video, transcript and viewer-overlay mask.
            captions = json.loads(review.bottom_subtitles.resolve(manifest.parent).read_bytes())["rows"]
        primary = second = None
        if review.cross_transcript:
            primary = Draft.model_validate_json(snap.media.draft.resolve(manifest.parent).read_bytes())
            second = load_cross_draft(review.cross_transcript.resolve(manifest.parent), primary, snap.media.draft.sha256)
        for turn in review.exchanges:
            if turn.audience and turn.audience.decision != "confirmed":
                excluded.append({"review_sha256": snap.media.review.sha256, "reply_time": turn.reply_time.model_dump(),
                                 "reason": turn.audience.decision})
                continue
            packet = {
                "speaker": review.speaker,
                "cue_kind": turn.cue_kind,
                "cue": turn.cue,
                "source_reply": turn.reply,
                "observed_action": turn.observation,
            }
            observed_origin = cue_origin(turn, primary, second) if use_readback else cue_origin(turn)
            if only_readbacks and observed_origin != "host_readback":
                excluded.append({"review_sha256": snap.media.review.sha256, "cue_time": turn.cue_time.model_dump(),
                                 "reply_time": turn.reply_time.model_dump(), "reason": "no_verified_host_readback"})
                continue
            if observed_origin == "host_readback":
                packet["readback_context"] = readback_context(turn, primary, second)
                tails = trailing_speech(turn.reply, reply_window(turn, primary, second))
                if tails and all(len(tail) >= 7 for tail in tails):
                    packet["following_speech_to_review"] = {"primary": tails[0], "independent": tails[1]}
            elif observed_origin == "simulated" and primary and second:
                packet["recording_context"] = readback_context(turn, primary, second)
            if captions and primary and second:
                lines = []
                for row in captions:
                    when = row["seconds"]
                    if not turn.cue_time.start <= when <= turn.reply_time.end:
                        continue
                    if (row["role_hint"] == "quoted_or_editorial" or
                            any(audio_support(row["ocr"], audio_at(draft, when, when + .1)) < .8
                                for draft in (primary, second))):
                        continue
                    lines.append({key: row[key] for key in ("seconds", "ocr", "role_hint")})
                if lines:
                    packet["bottom_subtitles"] = {"sha256": review.bottom_subtitles.sha256, "rows": lines}
            previous = []
            alternatives = cue_variants if review.split == "train" else 0
            for variant in range(alternatives + 1):
                origin = "simulated" if variant else observed_origin
                raw = json.dumps(packet, ensure_ascii=False)
                if variant:
                    raw += ("\n这是训练专用的另一条观众来话。原答逐字固定，另换一个仍然与同一触发语相容的具体切入点，"
                            "不要只是替换同义词、照搬原话，或照抄原答提示词。若改变指代会让原答不成立，保留原指代。"
                            "以下为已出现过的来话：" + json.dumps(previous, ensure_ascii=False))
                user, author_receipt = turn.cue, None
                if origin == "simulated":
                    cue = author.generate(
                        "根据这段已核验的互动，另拟一句观众会自然发来的话，让主播的原答能直接承接。"
                        "忠实保留来意和语境，不写答案、角色卡、舞台说明或用户未被观察到的私事。"
                        "主播读出的内容可能是转述。保留是谁做事、谁被问到；把主播视角的‘问我’还原为观众向主播发问。"
                        "新的来话只用作模拟。\n" + raw,
                        AudienceLine,
                    )
                    user, origin = remove_speaker_label(cue.text.strip(), "user"), "simulated"
                    author_receipt = author.last_receipt["request"]
                messages = [{"role": "user", "content": user}, {"role": "assistant", "content": turn.reply}]
                prompt = (
                    LIVE_REVIEW + "\n独立检查整组消息。来话必须与所记录的触发语含义一致，原答必须能在眼前直接回应它。"
                    "离开画面便无法理解、需要虚构现场细节、把主播念弹幕误当应答时退回。"
                    "user_origin 为 host_readback 时，先看 readback_context 中两份局部转写，核对这句话的归属。"
                    "主播说出了这些字不等于来自观众。若是主播自己的追问、自问自答、复述第三人的话，"
                    "或上下文不能分清来话与主播的反应，relevant_to_recorded_cue 填 false。"
                    "比较两份转写中改变意思的词。若差异会换掉动作主体、所指对象或回答的意思，"
                    "且当前材料不能消除歧义，将 relevant_to_recorded_cue 填 false 并在 finding.explanation 中并列两种读法；语气词和无歧义的标点差异可放行。"
                    "若附 bottom_subtitles，可用同一时段经遮罩的底部字幕核实音近专名的写法。"
                    "字幕仅用于校字；来话归属仍须结合实际口播和前后文。"
                    "若含转播说明、半句或缺少眼前所问的对象，"
                    "致使原答不能独立承接，应退回。"
                    "分别站在录音里的主播和消息里的观众视角核对‘我、你’。若主播说‘问我……的’，"
                    "原样放入 user 后所问的人可能已经换了。若原答因此答错对象，"
                    "将 works_as_standalone_dialogue 填 false，并引用变换指代的原句。"
                    "若是观众真的在讲自己，再向主播发问，应按完整来话审查。"
                    "对于模拟来话，若有 recording_context，结合原音前后文判断主播是在说自己、"
                    "转述别人或回答谁。模拟消息要保留原答的对象；引文须出自已核验的 source_reply。"
                    "对照两份局部转写的紧接后文。若截在反问或重复处，而主播随后给出的理由才回应来意，"
                    "将 works_as_standalone_dialogue 填 false，并指出被截掉的承接。"
                    "following_speech_to_review 是原时间窗里尚未摘录的后文，可能已经换题。"
                    "若 source_reply 包进了下一条弹幕或新话题，退回该配对。"
                    "若短句已完整回答，或后面转读新弹幕，按现有原答评判。"
                    "分别检查 answers_all_requests 和 scene_supported。逐项检查用户要的交付。"
                    "若原答称许多人同时刷屏、发生了开奖等，检查这条来话是否交代了该现场。"
                    "原录音能够证明主播当时说过这句话；移入单独对话时，现场事实仍需要对话依据。"
                    "按开放式互动检查，assistant_index 为 0，evidence_id 用 source_reply。\n"
                    + json.dumps({"recording": packet, "user_origin": origin, "messages": messages}, ensure_ascii=False)
                )
                result = reviewer.generate(prompt, TrainingPairReview)
                finding = result.finding
                errors = opening_errors(user, [speaker, *aliases], previous if variant else [])
                errors.extend(live_errors(messages, [0], [finding], {"source_reply": {"quote": turn.reply, "speaker": speaker}}))
                if finding.format_only or not result.relevant_to_recorded_cue or not result.works_as_standalone_dialogue:
                    errors.append(finding.explanation)
                if not result.answers_all_requests:
                    errors.append("原答未完成来话中的全部请求。")
                if not result.scene_supported:
                    errors.append("原答依赖当前用户消息未建立的现场事实。")
                rows.append(
                    {
                        **({"cue_variant": variant} if variant else {}),
                        "accepted": not errors,
                        "issues": list(dict.fromkeys(errors)),
                        "messages": messages,
                        "user_origin": origin,
                        "reply_origin": "verified_recording",
                        "source_url": snap.url,
                        "split": review.split,
                        "event": review.event,
                        "speaker": review.speaker,
                        "audio_sha256": bound["media_audio_sha256"],
                        "review_sha256": snap.media.review.sha256,
                        "cue_kind": turn.cue_kind,
                        "recorded_cue": turn.cue,
                        "cue_time": turn.cue_time.model_dump(),
                        "reply_time": turn.reply_time.model_dump(),
                        "author_receipt": author_receipt,
                        "review_receipt": reviewer.last_receipt["request"],
                        **({"following_speech_to_review": packet["following_speech_to_review"]}
                           if "following_speech_to_review" in packet else {}),
                        "assessment": result.model_dump(),
                        "assessment_version": 2,
                    }
                )
                previous.append(user)
    author_identity = {"backend": "recording", "model": speaker} if only_readbacks else author.identity
    binding = {"manifest_sha256": file_hash(manifest), "author": author_identity, "reviewer": reviewer.identity,
               "input_policy": "no_identity_v1", "aliases": list(aliases), "use_readback": use_readback}
    if only_readbacks:
        binding["only_readbacks"] = True
    if excluded or only_readbacks:
        binding["excluded"] = excluded
    if cue_variants:
        binding["cue_variants"] = cue_variants
    content = {"format": "reviewed-media-pairs/1", **binding, "rows": rows}
    path = directory / ("reviewed-pairs-" + digest(content)[:24] + ".json")
    write_json(path, content)
    return path
