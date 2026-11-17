from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import typer

from .adapters import catalog, make_adapter, registry
from .dataset_io import export_dataset as export
from .dataset_io import validate_export
from .engine import collect
from .generator import CodexCLI
from .http_client import Http
from .loom.cli import app as loom_app
from .models import AdapterError, Source, load_config
from .pipeline import build_dataset as build
from .store import Store

app = typer.Typer(help="可追溯的角色资料采集与 SFT 数据工具。")
channels_app = typer.Typer(help="查看渠道能力与接入要求。")
app.add_typer(channels_app, name="channels")
lyrics_app = typer.Typer(help="导入用户提供的歌词，并生成逐句溯源的唱词样本。")
app.add_typer(lyrics_app, name="lyrics")


def show(value):
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


def selected(value):
    return value.split(",") if value else None


def guarded(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (AdapterError, ValueError) as exc:
        show({"status": getattr(exc, "code", "invalid_config"), "error": str(exc)})
        raise typer.Exit(1) from exc


def channel_descriptions():
    descriptions = catalog()
    builtins = {d["id"] for d in descriptions}
    for name, cls in registry().items():
        if name not in builtins:
            description = cls.describe()
            if description.get("id") != name or description.get("api_version") != 1:
                raise ValueError(f"Invalid plugin description: {name}")
            descriptions.append(description)
    return descriptions


@channels_app.command("list")
def list_channels():
    show(channel_descriptions())


@channels_app.command("inspect")
def inspect_channel(name: str):
    matching = [c for c in channel_descriptions() if c["id"] == name or c["channel"] == name]
    if not matching:
        raise typer.BadParameter("Unknown channel or adapter")
    show({"adapters": matching, "source_config_schema": Source.model_json_schema()})


@app.command()
def check(config: Path = typer.Option(...), teacher: bool = False):
    cfg = guarded(load_config, config)
    http = Http(cfg.request_delay)
    results = []
    try:
        for source in cfg.selected():
            try:
                adapter = make_adapter(source, http)
                results.append({"source": source.id, **adapter.check(source)})
            except AdapterError as exc:
                results.append({"source": source.id, "status": exc.code, "message": str(exc)})
        output = {"sources": results}
        if teacher:
            output["teacher"] = guarded(lambda: CodexCLI(cfg.generation, cfg.workspace).check())
        show(output)
    finally:
        http.close()


@app.command("collect")
def collect_command(config: Path = typer.Option(...), channels: str | None = None, search: bool = True):
    cfg = guarded(load_config, config)
    show(guarded(collect, cfg, selected(channels), search=search))


@app.command("review-pilot")
def review_pilot(config: Path = typer.Option(...), recipe: Path = typer.Option(...)):
    """Generate at most 100 body-only review drafts; lyric requirements stay explicit."""
    from .pilot import run_pilot
    cfg = guarded(load_config, config)
    show(guarded(run_pilot, cfg, recipe))


@app.command("build")
def build_command(config: Path = typer.Option(...), target: int | None = None, channels: str | None = None,
                  recipe: Path | None = None, base_build_id: str | None = None,
                  max_new_samples: int | None = typer.Option(None, min=1)):
    cfg = guarded(load_config, config)
    show(guarded(build, cfg, target, selected(channels), recipe_path=recipe,
                 base_build_id=base_build_id, max_new_samples=max_new_samples))


@app.command()
def run(config: Path = typer.Option(...), target: int | None = None, channels: str | None = None,
        search: bool = True, recipe: Path | None = None):
    cfg = guarded(load_config, config)
    guarded(collect, cfg, selected(channels), search=search)
    show(guarded(build, cfg, target, selected(channels), recipe_path=recipe))


@app.command()
def status(config: Path | None = None, workspace: Path = Path("workspace")):
    cfg = guarded(load_config, config) if config else None
    store = Store(cfg.workspace if cfg else workspace)
    try:
        show(store.status(cfg.character.id if cfg else None))
    finally:
        store.close()


@app.command("export")
def export_command(build_id: str, config: Path = typer.Option(...), channels: str | None = None):
    cfg = guarded(load_config, config)
    if channels:
        chosen = {s.id for s in cfg.selected(selected(channels))}
        for source in cfg.sources:
            source.enabled = source.id in chosen
    store = Store(cfg.workspace)
    try:
        show({"output": str(guarded(export, cfg, store, build_id))})
    finally:
        store.close()


@app.command()
def validate(build_id: str, config: Path = typer.Option(...), framework: bool = False):
    """Check dataset files and provenance; optionally load through a configured training framework."""
    cfg = guarded(load_config, config)
    root = Path(cfg.workspace) / "exports" / build_id
    show(guarded(validate_export, root, character_id=cfg.character.id, build_id=build_id))
    if framework:
        from .lf_bridge import validate_llamafactory
        if not cfg.generation.training_template:
            raise typer.BadParameter("Configure training_template for framework validation")
        guarded(validate_llamafactory, cfg, root)


@app.command()
def documents(config: Path = typer.Option(...), channels: str | None = None):
    """Inspect/export enabled corpus documents as JSON, independently of a teacher model."""
    cfg = guarded(load_config, config)
    store = Store(cfg.workspace)
    try:
        show(store.selected_documents(cfg, cfg.selected(selected(channels))))
    finally:
        store.close()



@lyrics_app.command("import")
def import_lyric_files(config: Path = typer.Option(...), path: Path = typer.Option(...),
                       catalog: Path | None = typer.Option(None), source: str = "user_lyrics"):
    from .lyrics import import_lyrics
    show(guarded(import_lyrics, guarded(load_config, config), path, catalog, source))


@lyrics_app.command("check")
def check_lyric_files(config: Path = typer.Option(...)):
    from .lyrics import make_library
    cfg = guarded(load_config, config)
    store = Store(cfg.workspace)
    try:
        library = guarded(make_library, cfg, store)
        show({"songs": len(library["songs"]), "line_counts": library["line_counts"],
              "cross_split_identical_lines_excluded": library["cross_split_identical_lines_excluded"]})
    finally:
        store.close()


@app.command("review-lyrics")
def review_lyrics(config: Path = typer.Option(...), recipe: Path = typer.Option(...)):
    from .lyric_pilot import run_lyric_pilot
    show(guarded(run_lyric_pilot, guarded(load_config, config), recipe))


@lyrics_app.command("score")
def score_lyric_responses(config: Path = typer.Option(...), responses: Path = typer.Option(...),
                          prompts: Path = typer.Option(...)):
    from .lyric_eval import score_responses
    cfg = guarded(load_config, config)
    library = json.loads((Path(cfg.workspace) / "lyrics/library.json").read_text())
    if library.get("character") != cfg.character.id:
        raise typer.BadParameter("Lyric library belongs to a different character")
    records = [json.loads(line) for line in responses.read_text().splitlines() if line.strip()]
    expected = [json.loads(line)["id"] for line in prompts.read_text().splitlines() if line.strip()]
    show(guarded(score_responses, records, library, expected))


@app.command("expand-lyrics")
def expand_lyrics(config: Path = typer.Option(...), recipe: Path = typer.Option(...)):
    """Append the approved 100 extra samples; retain existing source and song splits."""
    from .lyric_expand import run_expansion
    show(guarded(run_expansion, guarded(load_config, config), recipe))


@app.command("snapshot")
def snapshot_command(config: Path = typer.Option(...), destination: Path = typer.Option(...)):
    """Publish a new immutable snapshot with derived catalogs and checksums."""
    from .snapshot import publish_snapshot
    show(guarded(publish_snapshot, guarded(load_config, config), destination))


class SystemVariant(str, Enum):
    frozen = "frozen"
    empty = "empty"
    short = "short"


@app.command("evaluate-role")
def evaluate_role_command(build_id: str, config: Path = typer.Option(...),
                          responses: Path = typer.Option(...), output: Path = typer.Option(...),
                          system_variant: SystemVariant = typer.Option(SystemVariant.frozen)):
    """分别审核模型实际回答的事实准确度与角色表达；不启动推理或训练。"""
    from .role_eval import evaluate_role
    show(guarded(evaluate_role, guarded(load_config, config), build_id, responses, output,
                 system_variant=system_variant.value))


@app.command("curriculum")
def curriculum_command(recipe: Path = typer.Option(...), output: Path = typer.Option(...),
                       max_new: int | None = typer.Option(None, min=1), plan_only: bool = False):
    """按证据卡和用户歌词库生成课程样本；支持计划预览及断点恢复。"""
    from .curriculum import run_curriculum
    report = guarded(run_curriculum, recipe, output, max_new=max_new, plan_only=plan_only)
    show({"status": report["status"], "accepted": report["accepted"], "target": report["target"],
          "remaining": len(report["gaps"]), "output": str(output),
          "training_ready": report["training_ready"]})


benchmark_app = typer.Typer(help="冻结自由演唱评测协议、保存评分并公平比较模型。")
app.add_typer(benchmark_app, name="benchmark")


@app.command('curriculum-recover')
def curriculum_recover(source: Path = typer.Option(...), recipe: Path = typer.Option(...),
                       output: Path = typer.Option(...)):
    from .curriculum_recovery import recover
    show(guarded(recover, source, recipe, output))

preferences_app = typer.Typer(help="从同题同历史的真实模型候选构建、核验并导出DPO偏好对。")
app.add_typer(preferences_app, name="preferences")


@preferences_app.command('build')
def preferences_build(input: Path = typer.Option(...), recipe: Path = typer.Option(...),
                      output: Path = typer.Option(...), parent_hash: str = typer.Option(...)):
    from .preferences import build
    show(guarded(build, input, recipe, output, parent_hash))


@preferences_app.command('validate')
def preferences_validate(directory: Path):
    from .preferences import validate
    show(guarded(validate, directory))


@preferences_app.command('export')
def preferences_export(directory: Path):
    from .preferences import export
    show(guarded(export, directory))


@preferences_app.command('revalidate')
def preferences_revalidate(directory: Path, input: Path = typer.Option(...),
                           output: Path = typer.Option(...), allow_incomplete: bool = False):
    from .preference_revalidate import revalidate
    show(guarded(revalidate, directory, input, output, allow_incomplete))


@app.command('prepare-factory')
def prepare_factory(records: Path = typer.Option(...), model: Path = typer.Option(...),
                    output: Path = typer.Option(...), cutoff_len: int = 2048,
                    factory_python: Path | None = typer.Option(None)):
    from .factory_supervision import prepare
    result = guarded(prepare, records, model, output, cutoff_len, factory_python=factory_python)
    show({k: v for k, v in result.items() if k != 'rows'})


@app.command('curriculum-migrate-deepening')
def curriculum_migrate_deepening(source: Path=typer.Option(...), recipe: Path=typer.Option(...),
                                output: Path=typer.Option(...)):
    from .curriculum_migration import migrate_deepening
    show(guarded(migrate_deepening,source,recipe,output))


@app.command('curriculum-migrate-repair-context')
def curriculum_migrate_repair_context(source: Path=typer.Option(...), recipe: Path=typer.Option(...),
                                     output: Path=typer.Option(...)):
    from .curriculum_migration import migrate_repair_context
    show(guarded(migrate_repair_context,source,recipe,output))


def benchmark_guard(fn, *args, **kwargs):
    try:
        return guarded(fn, *args, **kwargs)
    except OSError as exc:
        show({"status": "file_error", "error": str(exc)})
        raise typer.Exit(1) from exc


@benchmark_app.command("freeze")
def benchmark_freeze(recipe: Path = typer.Option(...), output: Path = typer.Option(...)):
    from .benchmark import freeze
    show(benchmark_guard(freeze, recipe, output))


@benchmark_app.command("score")
def benchmark_score(workspace: Path = typer.Option(...), run: Path = typer.Option(...)):
    from .benchmark import score
    show(benchmark_guard(score, workspace, run))


@benchmark_app.command("compare")
def benchmark_compare(left: list[Path] = typer.Option(...), right: list[Path] = typer.Option(...),
                      output: Path = typer.Option(...)):
    from .benchmark import compare
    show(benchmark_guard(compare, left, right, output))


@benchmark_app.command("status")
def benchmark_status(workspace: Path = typer.Option(...)):
    from .benchmark import status
    show(benchmark_guard(status, workspace))


@benchmark_app.command("lyrics-recognizable")
def benchmark_lyrics_recognizable(responses: Path = typer.Option(...), library: Path = typer.Option(...),
                                 cases: Path = typer.Option(...), output: Path = typer.Option(...)):
    """识别任意位置的改编歌词及原文关联；未识别改写待复核，保留旧评分。"""
    from .recognizable_lyrics_metrics import score_files
    show(benchmark_guard(score_files, responses, library, cases, output))

@app.command("export-records")
def export_records_command(records: Path = typer.Option(...), output: Path = typer.Option(...)):
    """离线导出版本化记录；保留来源和逐样本监督，不调用生成或训练。"""
    from .record_export import export_records
    show(guarded(export_records, records, output))


app.add_typer(loom_app, name="loom", help="统一证据、逐轮生成、审核与不可变发布流水线")

if __name__ == "__main__":
    app()
