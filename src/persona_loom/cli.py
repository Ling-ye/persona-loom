"""Application commands extend, rather than replace, the legacy PersonaLoom CLI."""
import json
from pathlib import Path

import typer
from persona_data.loom.cli import app
from .contracts import default_home
from .service import Workbench
from .media_cli import app as media

roles = typer.Typer(help="角色、已审核数据集与历史资产")
models = typer.Typer(help="模型版本、独立测评、分支与本地使用")
app.add_typer(roles,name="roles")
app.add_typer(models,name="models")
app.add_typer(media,name="media")


def output(value):
    typer.echo(json.dumps(value,ensure_ascii=False,indent=2))


workflow = typer.Typer(help="持久任务、阶段确认、恢复与取消")
app.add_typer(workflow, name="workflow")


@app.command("serve")
def serve(host: str = "127.0.0.1", port: int = 7860, home: Path = typer.Option(default_home())):
    """启动本地 Gradio 角色训练面板。"""
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise typer.BadParameter("首版仅支持本机访问。")
    import os
    local = ["localhost","127.0.0.1","::1"]
    for key in ("no_proxy","NO_PROXY"):
        bypass = [s for s in os.environ.get(key,"").split(",") if s]
        os.environ[key] = ",".join(dict.fromkeys([*bypass,*local]))
    import uvicorn
    from .http_api import build_app
    work = Workbench(home)
    try:
        uvicorn.run(build_app(work),host=host,port=port,access_log=False)
    finally:
        work.close()


@workflow.command("create")
def create(spec: Path, start: bool = False, home: Path = typer.Option(default_home())):
    """从不含密钥的 JSON 配置创建运行。"""
    work = Workbench(home)
    ident = work.create(json.loads(spec.read_text(encoding="utf-8-sig")))
    if start:
        work.start(ident)
    typer.echo(ident)


@workflow.command("status")
def status(run_id: str = "", home: Path = typer.Option(default_home())):
    work = Workbench(home)
    typer.echo(json.dumps(work.store.get(run_id) if run_id else work.store.list(), ensure_ascii=False, indent=2))


@workflow.command("design")
def dataset_design(run_id: str = typer.Argument(""), role: str = "", json_output: bool = typer.Option(False, "--json"), home: Path = typer.Option(default_home())):
    """查看出题设计、各分区证据和需要补充的语料。历史任务可只读预览。"""
    from .design_report import design_markdown
    view = Workbench(home).dataset_design(run_id, role_id=role)
    if json_output:
        output(view)
    else:
        typer.echo(design_markdown(view))


@workflow.command("resume")
def resume(run_id: str, home: Path = typer.Option(default_home())):
    typer.echo(json.dumps(Workbench(home).start(run_id), ensure_ascii=False, indent=2))


@workflow.command("approve")
def approve(run_id: str, fingerprint: str, advance: bool = False, home: Path = typer.Option(default_home())):
    work = Workbench(home)
    approval = work.approve(run_id,fingerprint)
    if advance and work.store.get(run_id)["status"] == "pending":
        work.start(run_id)
    typer.echo(approval.model_dump_json())


@workflow.command("choose-character")
def choose_character(run_id: str, index: int, home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).choose_character(run_id, index))


@workflow.command("cancel")
def cancel(run_id: str, home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).cancel(run_id))


@workflow.command("publish-target")
def publish_target(run_id: str, repo_id: str, version: str, private: bool = True,
                   home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).set_publication(run_id, {"repo_id":repo_id, "version":version, "private":private}))


@workflow.command("history")
def history(home: Path = typer.Option(default_home())):
    typer.echo(json.dumps(Workbench(home).history(), ensure_ascii=False, indent=2))


@roles.command("list")
def list_roles(home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.roles())


@roles.command("add")
def add_role(name: str, world: str, home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.resolve_role(name,world,create=True))


@roles.command("checkout-dataset")
def checkout_dataset(role: str, version: str, directory: Path, home: Path = typer.Option(default_home())):
    """将任一版本的全部已审核文件还原到新目录。"""
    from .catalog import Catalog
    from .datasets import checkout_version
    from .state import RunStore
    value = Catalog(RunStore(home)).dataset(role, version)
    typer.echo(str(checkout_version(value, directory)))


@roles.command("compact-datasets")
def compact_datasets(home: Path = typer.Option(default_home()),
                     dry_run: bool = typer.Option(False, "--dry-run", help="在临时目录试算占用并校验，保留原版本文件。")):
    """将本工作区的完整数据集快照迁入共享增量存储，并逐文件校验。"""
    from .catalog import Catalog
    from .dataset_storage import compact, preview_compaction
    from .state import RunStore
    catalog = Catalog(RunStore(home))
    output(preview_compaction(catalog) if dry_run else compact(catalog))


@roles.command("import-history")
def import_roles(home: Path = typer.Option(default_home())):
    from .history import import_history
    output(import_history(Workbench(home).catalog))


@roles.command("import-runs")
def import_runs(source: Path,home: Path = typer.Option(default_home())):
    from .history import import_workspace
    output(import_workspace(Workbench(home).catalog,source))


@roles.command("datasets")
def datasets(role: str, home: Path = typer.Option(default_home()), include_archived: bool = False):
    output(Workbench(home).catalog.datasets(role, include_archived=include_archived))


@roles.command("dataset-samples")
def dataset_samples(role: str, version: str, split: str = "", offset: int = 0, limit: int = 25,
                    home: Path = typer.Option(default_home())):
    from .dataset_versions import samples
    output(samples(Workbench(home).catalog, role, version, split, offset, limit))


@roles.command("edit-dataset")
def edit_dataset(role: str, version: str, request: Path, home: Path = typer.Option(default_home())):
    from .dataset_versions import EditBatch, revise
    output(revise(Workbench(home).catalog, role, version, EditBatch.model_validate_json(request.read_bytes())))


@roles.command("sources")
def role_sources(role: str, home: Path = typer.Option(default_home())):
    output(Workbench(home).workspace.sources.list(role))


@roles.command("add-source")
def role_add_source(role: str, kind: str, value: str, home: Path = typer.Option(default_home())):
    from .source_library import SourceInput
    entry = SourceInput(kind=kind, value=value)
    output(Workbench(home).workspace.sources.register(role, entry.kind, entry.value))


@roles.command("eval-suites")
def role_suites(role: str, home: Path = typer.Option(default_home())):
    output(Workbench(home).workspace.suites.list(role))


@roles.command("run")
def role_job(role: str, kind: str, request: Path, home: Path = typer.Option(default_home())):
    """用与网页相同的 JSON 请求启动 dataset、training 或 evaluation 任务。"""
    from .role_workspace import DatasetJob, TrainingJob, EvaluationJob
    schema = {"dataset": DatasetJob, "training": TrainingJob, "evaluation": EvaluationJob}.get(kind)
    if not schema:
        raise typer.BadParameter("任务种类应为 dataset、training 或 evaluation。")
    output(Workbench(home).workspace.create(role,schema.model_validate_json(request.read_bytes())))


@models.command("list")
def list_versions(role: str, base: str = "", home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.versions(role,base))


@models.command("continue")
def continue_model(role: str, version: str, dataset: str = typer.Argument(""), branch: str = "main", home: Path = typer.Option(default_home())):
    from .model_actions import start_version_task
    work = Workbench(home)
    dataset = work.catalog.training_dataset(role, dataset)
    if not dataset:
        raise typer.BadParameter("请指定训练数据集。")
    typer.echo(start_version_task(work,role,version,dataset,branch=branch))


@models.command("evaluate")
def evaluate_version(role: str, version: str, dataset: str, comparison: str = "", home: Path = typer.Option(default_home())):
    from .model_actions import start_version_task
    typer.echo(start_version_task(Workbench(home),role,version,dataset,evaluate=True,comparison=comparison))


@models.command("assessments")
def assessments(role: str, version: str, home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.assessments(role,version))


@models.command("fork")
def fork(role: str, version: str, branch: str, home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).catalog.fork(role,version,branch))


@models.command("favorite")
def favorite(role: str, version: str, home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).catalog.favorite(role,version))


@models.command("export")
def export(role: str, version: str, home: Path = typer.Option(default_home())):
    from .model_actions import export_version
    output(export_version(Workbench(home),role,version))


@models.command("chat")
def chat(role: str, version: str, message: str, home: Path = typer.Option(default_home())):
    from .model_actions import chat_version
    typer.echo(chat_version(Workbench(home),role,version,[{"role":"user","content":message}]))


if __name__ == "__main__":
    app()
