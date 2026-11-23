"""Application commands extend, rather than replace, the legacy PersonaLoom CLI."""
import json
from pathlib import Path

import typer
from persona_data.loom.cli import app
from .contracts import default_home
from .service import Workbench

roles = typer.Typer(help="角色、已审核数据集与历史资产")
models = typer.Typer(help="模型版本、独立测评、分支与本地使用")
app.add_typer(roles,name="roles")
app.add_typer(models,name="models")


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
    from .ui import build
    from .local_settings import settings_path
    work = Workbench(home)
    try:
        build(work=work).queue(default_concurrency_limit=4).launch(server_name=host, server_port=port,
            share=False, inbrowser=False, show_error=False, show_api=False, allowed_paths=[str(home.resolve())],
            blocked_paths=[str(settings_path(home).parent)])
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


@roles.command("import-history")
def import_roles(home: Path = typer.Option(default_home())):
    from .history import import_history
    output(import_history(Workbench(home).catalog))


@roles.command("import-runs")
def import_runs(source: Path,home: Path = typer.Option(default_home())):
    from .history import import_workspace
    output(import_workspace(Workbench(home).catalog,source))


@roles.command("datasets")
def datasets(role: str, home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.datasets(role))


@models.command("list")
def list_versions(role: str, base: str = "", home: Path = typer.Option(default_home())):
    output(Workbench(home).catalog.versions(role,base))


@models.command("continue")
def continue_model(role: str, version: str, dataset: str, branch: str = "main", home: Path = typer.Option(default_home())):
    from .model_actions import start_version_task
    typer.echo(start_version_task(Workbench(home),role,version,dataset,branch=branch))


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
