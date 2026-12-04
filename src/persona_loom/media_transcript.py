"""Bounded-memory timed ASR for review. The draft itself never enters training."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from persona_data.loom.store import file_hash, write_json
from persona_data.models import digest

from .contracts import Strict
from .media_capture import Capture


class Interval(Strict):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("结束时刻必须晚于起始时刻。")
        return self


class Segment(Interval):
    text: str


class Draft(Strict):
    capture_sha256: str
    model_sha256: str
    tokens_sha256: str
    language: str
    segments: list[Segment] = Field(min_length=1)


class CrossDraft(Draft):
    draft_sha256: str
    engine: Literal["paraformer"] = "paraformer"


def load_cross_draft(path, primary, primary_sha256):
    second = CrossDraft.model_validate_json(path.read_bytes())
    if (
        second.capture_sha256 != primary.capture_sha256
        or second.draft_sha256 != primary_sha256
        or second.model_sha256 == primary.model_sha256
    ):
        raise ValueError("交叉转写需要同一音轨、已绑定的首轮转写及独立模型。")
    return second


def audio_windows(path):
    import av
    import numpy as np

    with av.open(str(path)) as container:
        converter = av.AudioResampler(format="s16", layout="mono", rate=16000)
        origin = (container.start_time or 0) / av.time_base
        remaining = np.empty(0, dtype=np.float32)
        start = 0.0

        def resampled():
            for frame in container.decode(audio=0):
                yield from converter.resample(frame)
            yield from converter.resample(None)

        for frame in resampled():
            clock = (
                max(0.0, float(frame.time) - origin)
                if frame.time is not None
                else start + len(remaining) / 16000
            )
            if abs(clock - (start + len(remaining) / 16000)) > 0.1:
                if len(remaining):
                    yield start, remaining
                remaining = np.empty(0, dtype=np.float32)
                start = clock
            remaining = np.concatenate((remaining, frame.to_ndarray().ravel().astype(np.float32) / 32768))
            while len(remaining) >= 208000:
                # Cut at a quiet 100-ms boundary between six and twelve seconds.
                energy = (remaining[96000:192000].reshape(-1, 1600) ** 2).mean(axis=1)
                cut = 96000 + int(energy.argmin()) * 1600 + 800
                yield start, remaining[:cut]
                start += cut / 16000
                remaining = remaining[cut:]
        if len(remaining):
            yield start, remaining


def transcribe(directory, model, tokens, language="zh", threads=4):
    import sherpa_onnx

    directory = Path(directory)
    receipt = directory / "capture.json"
    source = Capture.model_validate_json(receipt.read_bytes())
    audio = source.audio.resolve(directory)
    binding = {
        "capture_sha256": file_hash(receipt),
        "model_sha256": file_hash(model),
        "tokens_sha256": file_hash(tokens),
        "language": language,
    }
    path = directory / "draft.json"
    if path.is_file():
        prior = Draft.model_validate_json(path.read_bytes())
        if all(getattr(prior, k) == v for k, v in binding.items()):
            return path
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(tokens), num_threads=threads, use_itn=True, language=language
    )
    write_json(path, Draft(**binding, segments=decode_segments(audio, recognizer)))
    return path


def cross_transcribe(directory, model, tokens, threads=4):
    """Produce a separate pass over the source audio without giving Paraformer the first transcript."""
    import sherpa_onnx

    directory = Path(directory)
    capture = directory / "capture.json"
    original = directory / "draft.json"
    primary = Draft.model_validate_json(original.read_bytes())
    receipt = Capture.model_validate_json(capture.read_bytes())
    audio = receipt.audio.resolve(directory)
    binding = {
        "capture_sha256": file_hash(capture),
        "draft_sha256": file_hash(original),
        "model_sha256": file_hash(model),
        "tokens_sha256": file_hash(tokens),
        "language": primary.language,
    }
    if primary.capture_sha256 != binding["capture_sha256"] or primary.model_sha256 == binding["model_sha256"]:
        raise ValueError("复核须使用同一录音和不同于首轮转写的模型。")
    path = directory / ("cross-asr-" + digest(binding)[:20] + ".json")
    if path.is_file():
        previous = CrossDraft.model_validate_json(path.read_bytes())
        if all(getattr(previous, k) == v for k, v in binding.items()):
            return path
        raise ValueError("已保存的交叉转写与其来源指纹不符。")
    recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(model), tokens=str(tokens), num_threads=threads
    )
    write_json(path, CrossDraft(**binding, segments=decode_segments(audio, recognizer)))
    return path


def decode_segments(audio, recognizer):
    segments = []
    for start, data in audio_windows(audio):
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, data)
        recognizer.decode_stream(stream)
        segments.append(
            Segment(start=round(start, 4), end=round(start + len(data) / 16000, 4), text=stream.result.text)
        )
    return segments
