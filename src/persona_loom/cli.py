"""Application commands extend, rather than replace, the legacy PersonaLoom CLI."""
import json
from pathlib import Path

import typer
from persona_data.loom.cli import app
from .contracts import RunSpec, default_home
from .service import Workbench

workflow = typer.Typer(help="持久任务、阶段确认、恢复与取消")
app.add_typer(workflow, name="workflow")


@app.command("serve")
def serve(host: str = "127.0.0.1", port: int = 7860, home: Path = typer.Option(default_home())):
    """启动本地 Gradio 角色训练面板。"""
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise typer.BadParameter("首版仅支持本机访问。")
    from .ui import build
    from .local_settings import settings_path
    build(home).queue(default_concurrency_limit=4).launch(server_name=host, server_port=port,
        share=False, inbrowser=False, show_error=False, allowed_paths=[str(home.resolve())],
        blocked_paths=[str(settings_path(home).parent)])


@workflow.command("create")
def create(spec: Path, home: Path = typer.Option(default_home())):
    """从不含密钥的 JSON 配置创建运行。"""
    work = Workbench(home)
    typer.echo(work.create(RunSpec.model_validate_json(spec.read_text()).model_dump()))


@workflow.command("status")
def status(run_id: str = "", home: Path = typer.Option(default_home())):
    work = Workbench(home)
    typer.echo(json.dumps(work.store.get(run_id) if run_id else work.store.list(), ensure_ascii=False, indent=2))


@workflow.command("resume")
def resume(run_id: str, home: Path = typer.Option(default_home())):
    typer.echo(json.dumps(Workbench(home).start(run_id), ensure_ascii=False, indent=2))


@workflow.command("approve")
def approve(run_id: str, fingerprint: str, home: Path = typer.Option(default_home())):
    typer.echo(Workbench(home).approve(run_id, fingerprint).model_dump_json())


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


if __name__ == "__main__":
    app()
