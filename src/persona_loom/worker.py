"""One detached process executes exactly one already-authorized stage."""
import json
import os
import signal
import sys
import traceback
from pathlib import Path

from persona_data.loom.store import write_json
from .backend import OpenAIBackend
from .contracts import RunSpec, StageResult, PublishSpec
from .state import RunStore


def execute(registry, run_id):
    row = registry.verify(run_id)
    spec = RunSpec.model_validate(row["spec"])
    root, stage = registry.directory(run_id), row["stage_name"]
    backend = OpenAIBackend(root / "api", spec) if stage in {"identify", "research", "pilot", "dataset", "evaluate"} else None
    if stage == "identify":
        from .research import identify
        value = identify(root, spec, backend)
        return StageResult(stage=stage, summary=value, artifacts={"identity":"identity.json"})
    if stage == "research":
        from .research import collect
        from .training import resolve_model
        from .dataflow import bootstrap
        search = OpenAIBackend(root / "api", spec, model=spec.search_model)
        value = collect(root, spec, backend, search)
        model = resolve_model(root, spec)
        artifacts = {"research":"research.json", "model":"model.json", "splits":"source-splits.json"}
        if value["ready"]:
            bootstrap(root, spec, backend)
            artifacts.update(corpus="corpus-ready.json", development="evaluation/development.jsonl", heldout="evaluation/heldout.jsonl")
            artifacts["corpus_inputs"] = "corpus-inputs.json"
        # Approval binds original bytes, normalized text and every evidence package.
        for directory in ("sources", "evidence"):
            for path in (root / directory).rglob("*"):
                if path.is_file():
                    relative = path.relative_to(root).as_posix()
                    artifacts[relative] = relative
        return StageResult(stage=stage, summary={"coverage":value["coverage"], "gaps":value["gaps"],
            "sources":len(value["documents"]), "failures":value["failures"], "conflicts":value["conflicts"],
            "base_model": {k:model[k] for k in ("path","template","revision")}, "api_usage":backend.usage()},
            artifacts=artifacts, quality_passed=value["ready"])
    if stage in {"pilot", "dataset"}:
        from .dataflow import generate_dataset
        value = generate_dataset(root, spec, backend, pilot=stage == "pilot")
        return StageResult(stage=stage, summary=value, artifacts={"dialogues":"pilot.jsonl" if stage == "pilot" else "dialogues.jsonl",
            **({"records":"records.jsonl"} if stage == "dataset" else {})})
    if stage == "prepare":
        from .training import prepare
        value = prepare(root, spec)
        return StageResult(stage=stage, summary=value, artifacts={"preparation":"preparation.json",
            "native_yaml":str(Path(value["native_yaml"]).relative_to(root)), "dataset":"dataset/manifest.json",
            "development_protocol":"protocol-development/manifest.json", "heldout_protocol":"protocol-heldout/manifest.json",
            "labels": str((Path(value["prepared"]) / "labels.json").relative_to(root)),
            "prepared": str((Path(value["prepared"]) / "manifest.json").relative_to(root)),
            "preflight": str((Path(value["checked"]) / "manifest.json").relative_to(root))})
    if stage == "train":
        from .training import train
        value = train(root, spec, prepared_root=registry.artifact_directory(row, "prepare"))
        return StageResult(stage=stage, summary=value, artifacts={"model":"selected-model.json", "training":"training/manifest.json"})
    if stage == "evaluate":
        from .evaluation import evaluate
        value = evaluate(root, spec, backend, registry)
        return StageResult(stage=stage, summary=value, artifacts={"evaluation":"evaluation-report.json"}, quality_passed=value["quality_passed"])
    if stage == "package":
        from .publishing import package
        value = package(root, prepared_root=registry.artifact_directory(row, "prepare"),
                        trained_root=registry.artifact_directory(row, "train"))
        return StageResult(stage=stage, summary={"files":value["files"], "quality_passed":value["quality_passed"],
            "publication":"请填写目标仓库、版本与可见性，然后生成发布预览。"}, artifacts={"manifest":"release/manifest.json"})
    if stage == "publish":
        from .publishing import upload
        value = upload(root, PublishSpec.model_validate_json((root / "publish-target.json").read_text()), token=os.environ.get("HF_TOKEN"))
        return StageResult(stage=stage, summary=value, artifacts={"publication":"publication.json"})
    raise ValueError("Unsupported stage")


def main():
    home, run_id, lease = sys.argv[1:]
    registry = RunStore(home)
    registry.attach(run_id, lease)
    def stop(*_):
        raise KeyboardInterrupt("Cancellation requested")
    signal.signal(signal.SIGTERM, stop)
    try:
        result = execute(registry, run_id)
        registry.finish(run_id, lease, result)
    except KeyboardInterrupt:
        registry.fail(run_id, lease, "用户取消；完成产物已保留。", status="cancelled")
    except Exception as exc:
        from persona_data.models import AdapterError
        # Exceptions from HTTP libraries may embed headers; expose only safe application errors.
        error = str(exc) if isinstance(exc, (ValueError, AdapterError, RuntimeError)) else type(exc).__name__
        for key in (os.environ.get("OPENAI_API_KEY"), os.environ.get("HF_TOKEN")):
            if key:
                error = error.replace(key, "[redacted]")
        registry.fail(run_id, lease, error)
        print(json.dumps({"stage_failed": True, "error": error}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
