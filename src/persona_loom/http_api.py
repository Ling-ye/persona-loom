"""Local HTTP bindings for the same durable operations exposed to the CLI."""

import json
import os
import shutil
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from persona_data.loom.store import file_hash

from . import clip_style_jobs
from .contracts import Strict, default_home
from .eval_suites import TEMPLATE, ImportSuite
from .dataset_versions import EditBatch, public_version, revise, samples
from .role_ui import SEARCH_MODELS, TEACHER_MODELS
from .role_workspace import DatasetJob, EvaluationJob, TrainingJob
from .source_library import SourceInput, supported


class DatasetFileResponse(FileResponse):
    """Keep the verified checkout alive until the final byte or a disconnected client."""

    async def __call__(self, scope, receive, send):
        with self.checkout:
            await super().__call__(scope, receive, send)


class RoleName(Strict):
    name: str = Field(min_length=1, max_length=160)


class View(Strict):
    page: Literal["dataset", "training", "evaluation"] | None = None
    base: str | None = None
    version: str | None = None
    dataset: str | None = None
    suite: str | None = None
    source_ids: list[str] | None = None
    excluded_sources: list[str] | None = None


class Approval(Strict):
    fingerprint: str


class Candidate(Strict):
    index: int = Field(ge=0)


class PreviewAction(Strict):
    version: str
    previous: tuple[str, str] = ("", "")


class Chat(Strict):
    version: str
    text: str = Field(min_length=1)


def build_app(work):
    import gradio as gr

    from .ui import build

    from contextlib import asynccontextmanager
    import asyncio

    @asynccontextmanager
    async def lifespan(app):
        async def recover():
            while True:
                await asyncio.to_thread(work.recover_builds)
                await asyncio.sleep(30)
        task = asyncio.create_task(recover())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    app = FastAPI(title="PersonaLoom", docs_url=None, redoc_url=None, lifespan=lifespan)
    api = APIRouter(prefix="/api/v1")
    role_api = APIRouter(prefix="/roles/{role}")
    service = work.workspace
    cat = work.catalog

    @app.middleware("http")
    async def local_request(request: Request, call_next):
        if request.url.path.startswith("/api/v1") and request.url.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            return JSONResponse({"detail": "请使用本机工作台地址。"}, status_code=403)
        if request.url.path.startswith("/api/v1") and request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and (
                urlsplit(origin).netloc != request.headers.get("host")
                or urlsplit(origin).scheme not in {"http", "https"}
            ):
                return JSONResponse({"detail": "请求来源与本机工作台不一致。"}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "请从本机工作台发起操作。"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": work.redact(str(exc))}, status_code=422)

    @app.exception_handler(OSError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": work.redact(str(exc))}, status_code=409)

    @app.exception_handler(RuntimeError)
    async def conflict(request, exc):
        return JSONResponse({"detail": work.redact(str(exc))}, status_code=409)

    @api.get("/roles")
    def roles():
        return {
            "roles": cat.roles(),
            "active": cat.view("__workbench__").get("active_role"),
            "teachers": TEACHER_MODELS,
            "search_models": SEARCH_MODELS,
        }

    @api.post("/roles")
    def register(body: RoleName):
        return cat.resolve_role(body.name, create=True)

    @role_api.patch("/view")
    def update_view(role: str, body: View):
        cat.role(role)
        if body.suite:
            service.suites.get(role, body.suite)
        if body.source_ids:
            service.sources.inputs(role, body.source_ids)
        for field, value in body.model_dump(exclude_none=True).items():
            cat.remember(role, field, value)
        with work.store.db() as db:
            db.execute(
                "INSERT OR REPLACE INTO role_views VALUES(?,?,?)", ("__workbench__", "active_role", role)
            )
        return cat.view(role)

    @role_api.get("/sources")
    def sources(role: str):
        return service.sources.list(role)

    @role_api.post("/sources")
    def add(role: str, body: SourceInput):
        return service.sources.register(role, body.kind, body.value, body.name)

    @role_api.put("/sources/{ident}")
    def replace(role: str, ident: str, body: SourceInput):
        return service.sources.replace(role, ident, body)

    @role_api.post("/sources/upload")
    def upload(role: str, file: UploadFile = File(...)):
        cat.role(role)
        name = Path((file.filename or "").replace("\\", "/")).name
        if not name or not supported(Path(name)):
            raise ValueError("请选择支持的资料文件。")
        folder = work.store.home / "uploads" / role
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            pending = Path(temp.name)
        try:
            with pending.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            target = folder / file_hash(pending) / name
            target.parent.mkdir(exist_ok=True)
            os.replace(pending, target)
            return service.sources.register(role, "file", str(target), name)
        finally:
            pending.unlink(missing_ok=True)

    @role_api.get("/sources/{ident}")
    def source(role: str, ident: str, snapshot: str = "", document: str = ""):
        return service.sources.detail(role, ident, snapshot, document)

    @role_api.get("/datasets")
    def datasets(role: str):
        cat.role(role)
        return [public_version(d) for d in cat.datasets(role)]

    @role_api.post("/datasets/{ident}/clip-style", status_code=202)
    def start_style(role: str, ident: str, body: clip_style_jobs.StyleJob):
        return clip_style_jobs.submit(work, role, ident, body)

    @role_api.get("/datasets/{ident}/clip-style")
    def style_status(role: str, ident: str):
        return clip_style_jobs.state(work, role, ident)

    @role_api.get("/datasets/{ident}/samples")
    def dataset_samples(role: str, ident: str, split: str = "", offset: int = 0, limit: int = 25):
        return samples(cat, role, ident, split, offset, limit)

    @role_api.get("/datasets/{ident}/export/{split}")
    def download_dataset(role: str, ident: str, split: Literal["train", "validation"]):
        from .datasets import checked_paths
        from persona_data.loom.store import read_rows

        with ExitStack() as checkout:
            paths = checkout.enter_context(checked_paths(cat.dataset(role, ident)))
            if split in paths:
                response = DatasetFileResponse(paths[split], filename=f"{ident[:8]}-{split}.jsonl",
                                               media_type="application/x-ndjson")
                response.checkout = checkout.pop_all()
                return response
            records = (r for r in read_rows(paths["records"]) if r["split"] == split)
            content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        return Response(content, media_type="application/x-ndjson",
                        headers={"Content-Disposition": f'attachment; filename="{ident[:8]}-{split}.jsonl"'})

    @role_api.post("/datasets/{ident}/revisions")
    def dataset_revision(role: str, ident: str, body: EditBatch):
        return revise(cat, role, ident, body)

    @role_api.get("/versions")
    def versions(role: str):
        return service.models(role)

    @role_api.post("/dataset-runs", status_code=202)
    def collect(role: str, body: DatasetJob):
        return service.create(role, body)

    @role_api.post("/training-runs", status_code=202)
    def train(role: str, body: TrainingJob):
        return service.create(role, body)

    @role_api.post("/eval-runs", status_code=202)
    def evaluate(role: str, body: EvaluationJob):
        return service.create(role, body)

    @role_api.get("/eval-suites")
    def suites(role: str):
        return service.suites.list(role)

    @role_api.get("/eval-suites/template")
    def template(role: str):
        cat.role(role)
        return Response(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in TEMPLATE),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="persona-eval-template.jsonl"'},
        )

    @role_api.post("/eval-suites/import")
    def import_suite(role: str, body: ImportSuite):
        return service.suites.import_jsonl(role, body)

    @role_api.get("/assessments")
    def assessments(role: str):
        return service.assessments.summaries(role)

    @role_api.get("/assessments/{ident}")
    def assessment(role: str, ident: str):
        return service.assessments.detail(role, ident)

    @role_api.get("/assessment-series")
    def series(
        role: str,
        suite_id: str,
        split: str,
        version: str,
        mode: Literal["versions", "time"] = "versions",
        metric: str = "overall",
    ):
        return service.assessments.series(role, suite_id, split, version, mode, metric)

    @role_api.get("/runs")
    def runs(role: str):
        return service.jobs(role)

    @role_api.get("/runs/{ident}")
    def run(role: str, ident: str):
        return service.run(role, ident)

    @role_api.post("/runs/{ident}/approve")
    def approve(role: str, ident: str, body: Approval):
        return service.approve(role, ident, body.fingerprint)

    @role_api.post("/runs/{ident}/resume")
    def resume(role: str, ident: str):
        cat.check_run(role, ident)
        work.start(ident)
        return service.run(role, ident)

    @role_api.post("/runs/{ident}/cancel")
    def cancel(role: str, ident: str):
        cat.check_run(role, ident)
        return {"message": work.cancel(ident)}

    @role_api.post("/runs/{ident}/candidate")
    def choose(role: str, ident: str, body: Candidate):
        cat.check_run(role, ident)
        work.choose_character(ident, body.index)
        return service.run(role, ident)

    @role_api.get("/preview")
    def preview(role: str, version: str = ""):
        cat.role(role)
        return {
            "status": asdict(work.preview.status()),
            "messages": cat.conversation(role, version) if version else [],
        }

    @role_api.post("/preview/start")
    def start_preview(role: str, body: PreviewAction):
        work.preview.start(role, body.version, previous=body.previous)
        return asdict(work.preview.status())

    @role_api.post("/preview/stop")
    def stop_preview(role: str, body: PreviewAction):
        cat.role(role)
        work.preview.stop(expected=body.previous)
        return asdict(work.preview.status())

    @role_api.post("/preview/chat")
    def chat(role: str, body: Chat):
        return work.preview.chat(role, body.version, body.text)

    @role_api.post("/preview/clear")
    def clear(role: str, body: PreviewAction):
        cat.save_chat(role, body.version, cat.conversation(role, body.version), [])
        return []

    if work.store.home == default_home() and not cat.versions("isekaijoucho"):
        from .history import import_history

        import_history(cat)
    api.include_router(role_api)
    app.include_router(api)
    app.mount(
        "/workbench-assets", StaticFiles(directory=Path(__file__).parent / "web"), name="workbench-assets"
    )
    return gr.mount_gradio_app(
        app, build(work=work), path="/", show_api=False, blocked_paths=[str(work.store.home / "settings")]
    )
