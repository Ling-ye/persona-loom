"""Workbench entry point for the same recording-backed builder as the media CLI."""

import json
from threading import Thread

from persona_data.loom.store import write_json
from persona_data.models import digest

from .clip_style_dataset import build_style_dataset
from .clip_workspace import acquire
from .contracts import CodexEffort, RunSpec, Strict


class StyleJob(Strict):
    teacher_model: str = "gpt-6.1-sol"
    effort: CodexEffort = "high"
    fast: bool = True


def directory(work, role, version):
    work.catalog.dataset(role, version)
    return work.store.home / "style-builds" / digest([role, version])


def state(work, role, version):
    folder = directory(work, role, version)
    path = folder / "job.json"
    if not path.is_file():
        return {"status": "idle"}
    status = json.loads(path.read_bytes())
    if status["status"] == "running":
        if lock := acquire(folder):
            lock.close()
            status = json.loads(path.read_bytes())
            if status["status"] == "running":
                status["status"] = "interrupted"
        else:
            run = folder / status["request"]
            if (run / "patterns.json").is_file():
                status["cards"] = len(json.loads((run / "patterns.json").read_bytes())["cards"])
                status["reviewed"] = sum(1 for _ in run.glob("*/reviewed-candidates.json"))
    return status


def submit(work, role, version, settings):
    folder = directory(work, role, version)
    folder.mkdir(parents=True, exist_ok=True)
    lock = acquire(folder)
    if lock is None:
        return {"status": "running"}
    stamp = digest(["clip-style/2", role, version, settings.model_dump()])
    try:
        previous = json.loads((folder / "job.json").read_bytes()) if (folder / "job.json").is_file() else {}
        if previous.get("request") == stamp and previous["status"] == "complete":
            lock.close()
            return previous
        spec = RunSpec(
            kind="dataset",
            character=work.catalog.role(role)["name"],
            teacher_model=settings.teacher_model,
            codex_reasoning_effort=settings.effort,
            codex_service_tier="fast" if settings.fast else None,
        )

        def save(status, **fields):
            value = {"status": status, "request": stamp, **fields}
            write_json(folder / "job.json", value)
            return value

        def build():
            try:
                result = build_style_dataset(work, role, version, folder / stamp, spec, delayed_recall=True)
                save(
                    "complete",
                    dataset=result["dataset"]["id"],
                    added=len(result["added"]),
                    rejected=result["rejected"],
                    patterns=result["patterns"],
                    recall_coverage=result["recall_coverage"],
                )
            except Exception as exc:  # noqa: BLE001 - Surface worker failures to the polling client.
                save("failed", error=str(exc))
            finally:
                lock.close()

        status = save("running")
        Thread(target=build, daemon=True).start()
        return status
    except BaseException:
        lock.close()
        raise
