"""Read the host's lower subtitle band and compare text with the simultaneous audio draft."""

import json
import re
import unicodedata
from math import ceil, isfinite
from pathlib import Path

from persona_data.loom.store import file_hash, write_json

from .media_capture import Capture
from .media_transcript import Draft

BOTTOM_BAND = (0.02, 0.78, 0.98, 0.99)
CHAT_MASK = (0, 0, 0.48, 0.58)
_DAY_WORDS = ("一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 "
              "二十 二十一 二十二 二十三 二十四 二十五 二十六 二十七 二十八 二十九 "
              "三十 三十一").split()
_CALENDAR_NUMBERS = {s: n for n, word in enumerate(_DAY_WORDS, 1) for s in (str(n), word)}
_MONTH_DAY = re.compile(r"(?<![0-9零〇一二三四五六七八九十百千万])([0-9一二三四五六七八九十]{1,3})月"
                        r"([0-9一二三四五六七八九十]{1,3})(日|号)")


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _calendar_dates(text):
    dates = set()
    def render(match):
        month, day = (_CALENDAR_NUMBERS.get(s, 0) for s in match.group(1, 2))
        if not 1 <= month <= 12 or not day:
            return match[0]
        dates.add((month, day))
        return f"{month}月{day}{match[3]}"
    return _MONTH_DAY.sub(render, text), dates


def audio_support(text, audio):
    """Best local edit similarity; unrelated text before or after the quote is free."""
    target, source = normalized(text), normalized(audio)
    if not target or not source:
        return 0.0
    if "月" in target and "月" in source:
        rendered, expected_dates = _calendar_dates(target)
        if expected_dates:
            spoken, heard_dates = _calendar_dates(source)
            if heard_dates and not expected_dates.issubset(heard_dates):
                return 0.0
            if heard_dates and rendered in spoken:
                return 1.0
    if target in source:
        return 1.0
    previous = [0] * (len(source) + 1)
    for i, c in enumerate(target, 1):
        current = [i]
        for j, other in enumerate(source, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (c != other)))
        previous = current
    return max(0.0, 1 - min(previous) / len(target))


def audio_at(draft, start, end):
    return " ".join(s.text for s in draft.segments if s.start < end and s.end > start)


def subtitle_band(img, region=BOTTOM_BAND):
    """Work only on a relative subtitle crop; never expose the upper-left chat overlay to OCR."""
    x1, y1, x2, y2 = region
    if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
        raise ValueError("字幕区域应为 0 到 1 之间的左、上、右、下边界。")
    w, h = img.size
    left, top, right, bottom = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
    if right <= left or bottom <= top:
        raise ValueError("字幕区域没有像素。")
    band = img.crop((left, top, right, bottom))
    # A custom region may extend above the default lower band.
    chat_right, chat_bottom = min(right, ceil(CHAT_MASK[2] * w)), min(bottom, ceil(CHAT_MASK[3] * h))
    if chat_right > left and chat_bottom > top:
        band.paste(0, (0, 0, chat_right - left, chat_bottom - top))
    return band


def caption_role(text):
    text = unicodedata.normalize("NFKC", text).strip()
    if re.search(
        r"(?:\(|【|\[)\s*(?:[读念]\s*)?(?:弹幕|SC)\s*(?:\)|】|\]|:)|^(?:主播)?[读念]\s*(?:弹幕|SC)\s*:",
        text,
        re.IGNORECASE,
    ):
        return "host_readback"
    if text and text[0] in "(【[" and text[-1] in ")】]":
        return "quoted_or_editorial"
    return "speaker_unverified"


def crosses_subtitle_center(box, width):
    """Ignore captions confined to either side panel of the default bottom crop."""
    xs = [point[0] for point in box]
    return bool(xs) and min(xs) <= 0.64 * width and max(xs) >= 0.32 * width


def sampled_frames(container, times):
    """Read nearby samples in sequence, seeking over the unrequested portions of long recordings."""
    import av

    origin = (container.start_time or 0) / av.time_base
    frames = iter(container.decode(video=0))
    index, previous = 0, 0.0
    while index < len(times):
        if times[index] - previous > 5:
            try:
                container.seek(int((origin + times[index]) * av.time_base), backward=True)
            except av.FFmpegError:
                pass
            else:
                frames = iter(container.decode(video=0))
        for frame in frames:
            if frame.time is None:
                continue
            seconds = float(frame.time) - origin
            if seconds < times[index]:
                continue
            while index < len(times) and times[index] <= seconds:
                index += 1
            previous = seconds
            yield seconds, frame
            break
        else:
            return


def read_subtitles(directory, *, region=BOTTOM_BAND, windows=(), interval=1.0):
    from importlib.metadata import version

    import av
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    directory = Path(directory)
    if not isfinite(interval) or interval <= 0:
        raise ValueError("采样间隔必须大于零。")
    receipt = directory / "capture.json"
    cap = Capture.model_validate_json(receipt.read_bytes())
    if not cap.video:
        raise ValueError("该录音没有字幕画面。")
    video = cap.video.resolve(directory)
    cap.audio.resolve(directory)
    draft_path = directory / "draft.json"
    draft = Draft.model_validate_json(draft_path.read_bytes())
    if file_hash(receipt) != draft.capture_sha256:
        raise ValueError("音频草稿和采集文件不对应。")
    windows = sorted(windows) or [(0, draft.segments[-1].end)]
    if any(not (isfinite(a) and isfinite(b) and 0 <= a < b <= draft.segments[-1].end) for a, b in windows):
        raise ValueError("字幕采样时间窗必须在已转写音轨范围内，结束秒数须大于起始秒数。")
    out = directory / ("caption-audit.json" if windows != [(0, draft.segments[-1].end)] else "captions.json")
    binding = {
        "region": list(region),
        "masked_top_left": list(CHAT_MASK),
        "draft_sha256": file_hash(draft_path),
        "video_sha256": cap.video.sha256,
        "engine": "rapidocr-onnxruntime",
        "engine_version": version("rapidocr-onnxruntime"),
        "windows": [list(w) for w in windows],
        "interval": interval,
        "policy": "masked_subtitles_v3",
    }
    if out.is_file():
        previous = json.loads(out.read_bytes())
        if all(previous.get(k) == v for k, v in binding.items()) and isinstance(previous.get("rows"), list):
            return out
    times = sorted(
        {
            round(start + n * interval, 3)
            for start, end in windows
            for n in range(int((end - start) / interval) + 1)
            if start + n * interval < end
        }
    )
    rows = []
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    with av.open(str(video)) as container:
        for sec, frame in sampled_frames(container, times):
            band = subtitle_band(frame.to_image(), region)
            lines, _ = ocr(np.asarray(band.convert("RGB"))[:, :, ::-1].copy(), use_cls=False)
            audio = audio_at(draft, max(0, sec - 1), sec + 1)
            for box, text, confidence in lines or ():
                if tuple(region) == BOTTOM_BAND and not crosses_subtitle_center(box, band.width):
                    continue
                if len(normalized(text)) < 2:
                    continue
                score = audio_support(text, audio)
                # Title cards, player HUD and channel logos can also occupy the lower band.
                if score < 0.6 or confidence < 0.65:
                    continue
                rows.append(
                    {
                        "seconds": round(sec, 3),
                        "ocr": text,
                        "role_hint": caption_role(text),
                        "audio_similarity": round(score, 3),
                        "ocr_confidence": round(confidence, 3),
                    }
                )
    write_json(out, {"status": "needs_review", **binding, "rows": rows})
    return out
