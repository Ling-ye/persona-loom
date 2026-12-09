"""Command-line entry points for acquiring and reviewing interaction evidence."""

from pathlib import Path
from typing import Annotated

import typer

from .contracts import DEFAULT_SEARCH_MODEL, default_home
from .media_capture import Capture, bilibili_part, capture
from .media_review import MediaReview, register_reviewed, seal
from .media_subtitles import BOTTOM_BAND
from .media_transcript import transcribe

app = typer.Typer(help="采集 B 站切片或本地录制内容，提取带时码的主播互动。")
DEFAULT_REGION = ",".join(map(str, BOTTOM_BAND))


@app.command("capture")
def acquire(source: str, directory: Path, source_url: str = "", title: str = "", windows_https: bool = False):
    """保存分 P 音视频轨或本地录制文件、原始地址和文件指纹。"""
    typer.echo(capture(source, directory, source_url=source_url, title=title, windows_https=windows_https))


@app.command("discover")
def discover(
    speaker: str, directory: Path, focus: str = "接弹幕、回应玩笑和日常聊天", home: Path | None = None
):
    """用工作台的联网检索查找切片，将候选视频页写入 clip-discovery.json。"""
    import httpx

    from .backend import OpenAIBackend
    from .contracts import RunSpec
    from .local_settings import LocalSettings
    from .media_capture import discover_clips
    from .worker_network import windows_worker_proxy

    spec = RunSpec(kind="dataset", character=speaker)
    with windows_worker_proxy(), httpx.Client(timeout=15, follow_redirects=True) as client:
        backend = OpenAIBackend(
            directory / "search-api",
            spec,
            model=spec.search_model,
            api_key=LocalSettings(home or default_home()).effective()["openai_api_key"],
        )
        typer.echo(discover_clips(directory, speaker, focus, backend, client=client))


@app.command("collect")
def collect_clip(
    source: str,
    directory: Path,
    speaker: str,
    model: Path,
    tokens: Path,
    region: str = DEFAULT_REGION,
    ocr: bool = True,
    source_url: str = "",
    title: str = "",
    cross_model: Path | None = None,
    cross_tokens: Path | None = None,
    teacher_model: str = DEFAULT_SEARCH_MODEL,
    effort: str = "medium",
    fast: bool = False,
    windows_https: bool = False,
    local_bundle: Path | None = None,
):
    """从视频链接或本地录制文件采集到可回放的候选，可在同一目录重试。"""
    from persona_data.loom.store import file_hash

    if (cross_model is None) != (cross_tokens is None):
        raise typer.BadParameter("独立转写须同时给出 --cross-model 和 --cross-tokens。")
    receipt = directory / "capture.json"
    if not receipt.exists():
        capture(source, directory, source_url=source_url, title=title, windows_https=windows_https)
    record = Capture.model_validate_json(receipt.read_bytes())
    if source.startswith(("http://", "https://")):
        same = bilibili_part(source) == bilibili_part(record.url)
    else:
        local = Path(source).expanduser().resolve(strict=True)
        same = file_hash(local) == record.audio.sha256 and record.url == (source_url or local.as_uri())
    if not same:
        raise ValueError("该目录已绑定其他媒体，请为新来源选择另一个目录。")
    transcribe(directory, model, tokens)
    if ocr and record.video:
        subtitles(directory, region, None)
    second = None
    if cross_model is not None:
        from .media_transcript import cross_transcribe

        second = cross_transcribe(directory, cross_model, cross_tokens)
    candidates(directory, speaker, frames=True, captions=ocr, cross_transcript=second,
               teacher_model=teacher_model, effort=effort, fast=fast, local_bundle=local_bundle)


@app.command("transcribe")
def draft(directory: Path, model: Path, tokens: Path, language: str = "zh", threads: int = 4):
    """用本地 SenseVoice 模型从音轨生成待校对的 draft.json。"""
    typer.echo(transcribe(directory, model, tokens, language, threads))


@app.command("review-schema")
def review_schema():
    """输出人工或代理核验文件的 JSON Schema。"""
    import json

    typer.echo(json.dumps(MediaReview.model_json_schema(), ensure_ascii=False, indent=2))


@app.command("cross-transcribe")
def cross_draft(directory: Path, model: Path, tokens: Path, threads: int = 4):
    """用独立的本地 Paraformer 模型复核原音轨，输出可附到核验记录的指纹。"""
    import json

    from persona_data.loom.store import file_hash

    from .media_transcript import cross_transcribe

    path = cross_transcribe(directory, model, tokens, threads)
    typer.echo(json.dumps({"file": path.name, "sha256": file_hash(path)}, ensure_ascii=False))


@app.command("subtitles")
def subtitles(
    directory: Path, region: str = DEFAULT_REGION, review: Path | None = None, window: list[str] | None = None
):
    """读取下方主播字幕，屏蔽左上观众弹幕。可指定核验文件以限定播放区间。"""
    from .media_subtitles import read_subtitles

    windows = []
    if review:
        record = MediaReview.model_validate_json(review.read_bytes())
        windows = [(x.reply_time.start, x.reply_time.end) for x in record.exchanges]
    for span in window or ():
        try:
            start, end = map(float, span.split(":"))
        except ValueError as exc:
            raise typer.BadParameter("时间窗应写作 起始秒:结束秒，例如 420:450。") from exc
        windows.append((start, end))
    typer.echo(read_subtitles(directory, region=tuple(float(n) for n in region.split(",")), windows=windows))


@app.command("candidates")
def candidates(directory: Path, speaker: str, frames: bool = True, captions: bool = True,
               cross_transcript: Path | None = None, teacher_model: str = DEFAULT_SEARCH_MODEL,
               effort: str = "medium", fast: bool = False, local_bundle: Path | None = None):
    """定位疑似读弹幕和回话，导出待核对时间窗和回放截图。"""
    from .codex_backend import teacher
    from .contracts import RunSpec
    from .media_candidates import suggest

    options = {"frames": frames, "use_captions": captions, "cross_transcript": cross_transcript}
    if local_bundle:
        from lf_tools.config import Bundle
        from .local_audit import LocalAudit

        bundle = Bundle(local_bundle)
        with LocalAudit(bundle, bundle.model.local_path, bundle.model.template, directory / "local-candidates") as local:
            typer.echo(suggest(directory, speaker, local, **options))
        return
    spec = RunSpec(
        kind="dataset",
        character=speaker,
        sources=[str(directory.resolve() / "draft.json")],
        teacher_backend="codex",
        teacher_model=teacher_model,
        codex_reasoning_effort=effort,
        codex_service_tier="fast" if fast else None,
        supplement_web=False,
    )
    typer.echo(suggest(directory, speaker, teacher(directory / "candidate-api", spec, "research"), **options))


@app.command("verify")
def verify(directory: Path, review: Path, role: str = "", home: Path | None = None,
           bottom_subtitles: Annotated[Path | None, typer.Option(help="绑定经左上遮罩生成的本片底部字幕回执，用于核对音近词。")] = None):
    """校验已复核的互动，生成普通采集任务可选的来源清单。可同时登记到角色。"""
    from .service import Workbench

    path = seal(directory, review, bottom_subtitles=bottom_subtitles)
    if role:
        work = Workbench(home or default_home())
        try:
            register_reviewed(work, role, path)
        finally:
            work.close()
    typer.echo(path)


@app.command("pairs")
def pairs(manifest: Path, directory: Path, speaker: str, alias: list[str] | None = None,
          local_bundle: Path | None = None, use_readback: bool = True, cue_variants: int = 0,
          only_readbacks: Annotated[bool, typer.Option(help="仅评审主播实际读出并回应的来话，无法验证的片段记入排除清单。")] = False,
          teacher_model: str = DEFAULT_SEARCH_MODEL, effort: str = "medium", fast: bool = False,
          local_author_bundle: Annotated[Path | None, typer.Option(help="在本机拟写观众来话，使用配置的 Codex 模型独立审核。")] = None):
    """将核验过的主播原答配成训练候选，保存逐条审核和来话出处。"""
    from .codex_backend import teacher
    from .contracts import RunSpec
    from .media_pairs import prepare_pairs

    if local_author_bundle and (local_bundle or only_readbacks):
        raise typer.BadParameter("本机拟写加独立审核适用于需要拟写的互动；请选择一种拟写与审核配置。")
    spec = RunSpec(kind="dataset", character=speaker, sources=[str(manifest.resolve())], teacher_backend="codex",
                   teacher_model=teacher_model, codex_reasoning_effort=effort, codex_service_tier="fast" if fast else None)
    if bundle_path := local_bundle or local_author_bundle:
        from lf_tools.config import Bundle

        from .local_audit import LocalAudit

        bundle = Bundle(bundle_path)
        local_dir = directory / ("local-author" if local_author_bundle else "local-review")
        with LocalAudit(bundle, bundle.model.local_path, bundle.model.template, local_dir) as local:
            reviewer = teacher(directory / "review", spec, "evaluate") if local_author_bundle else local
            typer.echo(prepare_pairs(manifest, directory, speaker, local, reviewer, aliases=alias or [], use_readback=use_readback,
                                     cue_variants=cue_variants, only_readbacks=only_readbacks))
        return
    author = None if only_readbacks else teacher(directory / "author", spec, "generate")
    reviewer = teacher(directory / "review", spec, "evaluate")
    typer.echo(prepare_pairs(manifest, directory, speaker, author, reviewer, aliases=alias or [], use_readback=use_readback,
                             cue_variants=cue_variants, only_readbacks=only_readbacks))


@app.command("audience-frame")
def audience_frame(directory: Path, seconds: float = typer.Argument(min=0), region: str = "0,0,1,1"):
    """回放观众消息所在的画面；区域顺序是左、上、右、下，坐标为 0 至 1。"""
    from persona_data.models import digest
    from .media_candidates import inspect_frame

    record = Capture.model_validate_json((directory / "capture.json").read_bytes())
    box = tuple(float(v) for v in region.split(","))
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise typer.BadParameter("请给出画面内的四个归一化坐标。")
    if record.video is None:
        raise typer.BadParameter("该录音没有视频轨。")
    video = record.video.resolve(directory)
    path = directory / "audience-frames" / (digest([record.video.sha256, seconds, box])[:24] + ".png")
    path.parent.mkdir(exist_ok=True)
    if not inspect_frame(video, seconds, path, box, audience=True):
        raise typer.BadParameter("该时刻没有可解码的视频帧。")
    typer.echo(path)


@app.command("audience-build")
def audience_build(role: str, dataset: str, directory: Path, manifests: list[Path], home: Path | None = None):
    """从已归因的直播核验清单导出实录训练集与独立分区的观众来话。"""
    import json

    from .audience_dataset import build_audience
    from .service import Workbench

    work = Workbench(home or default_home())
    try:
        result = build_audience(work, role, dataset, manifests, directory)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        work.close()


@app.command("import-pairs")
def import_reviewed_pairs(role: str, dataset: str, manifest: Path, pairs_file: Path, home: Path | None = None):
    """将已通过的原答配对加入已采集该来源的数据集，生成可直接用于 SFT 的子版本。"""
    import json

    from .media_dataset import import_pairs
    from .service import Workbench

    work = Workbench(home or default_home())
    try:
        typer.echo(json.dumps(import_pairs(work, role, dataset, manifest, pairs_file), ensure_ascii=False))
    finally:
        work.close()


@app.command("coverage")
def coverage(role: str, dataset: str, balance: bool = False, home: Path | None = None):
    """核对实际监督到的录音覆盖；--balance 将重复拟问整理为新的子数据集。"""
    import json

    from .media_dataset import inspect_recordings
    from .service import Workbench

    work = Workbench(home or default_home())
    try:
        result = inspect_recordings(work, role, dataset, balance=balance)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        work.close()


@app.command("style-build")
def style_build(role: str, dataset: str, directory: Path, home: Path | None = None,
                teacher_model: str = "gpt-6.1-sol", effort: str = "high", fast: bool = False,
                reserved_cases: Path | None = None, workers: int = typer.Option(1, min=1, max=8),
                delayed_recall: bool = True,
                pattern_limit: Annotated[int | None, typer.Option(min=1, help="试样只使用前几张来源卡。")] = None):
    """从不同场次的主播原答提炼接话规律，独立审核模拟对话，保存可训练子版本。"""
    import json

    from .clip_style_dataset import build_style_dataset
    from .contracts import RunSpec
    from .service import Workbench

    work = Workbench(home or default_home())
    try:
        actor = work.catalog.role(role)
        spec = RunSpec(kind="dataset", character=actor["name"], teacher_model=teacher_model,
                       codex_reasoning_effort=effort, codex_service_tier="fast" if fast else None)
        reserved = json.loads(reserved_cases.read_text(encoding="utf-8")) if reserved_cases else []
        result = build_style_dataset(work, role, dataset, directory, spec, reserved_cases=reserved,
                                     workers=workers, delayed_recall=delayed_recall, pattern_limit=pattern_limit)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        work.close()
