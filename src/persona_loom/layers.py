"""Public layers over the durable internal stages. Both clients use these same executors."""

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from .backend import OpenAIBackend
from .codex_backend import teacher
from .contracts import PublishSpec, RunSpec, StageResult


@dataclass
class TaskContext:
    registry: object
    row: dict
    spec: RunSpec
    root: Path
    stage: str

    @cached_property
    def teacher(self):
        return teacher(self.root / "api", self.spec, self.stage)


@dataclass(frozen=True)
class Layer:
    name: str
    stages: dict

    def execute(self, task: TaskContext) -> StageResult:
        return self.stages[task.stage](task)


class DatabaseLayer(Layer):
    def execute(self, task: TaskContext) -> StageResult:
        if task.spec.dataset_id:
            from .datasets import imported_stage

            return imported_stage(task)
        return super().execute(task)


def identify_stage(task):
    root, stage, spec = task.root, task.stage, task.spec
    if task.spec.dataset_id:
        from .datasets import imported_stage

        return imported_stage(task)
    from .research import identify

    value = identify(root, spec, task.teacher)
    return StageResult(stage=stage, summary=value, artifacts={"identity": "identity.json"})


def research_stage(task):
    root, stage, spec = task.root, task.stage, task.spec
    from persona_data.loom.store import write_json
    from .curriculum import build_blueprint
    from .dataflow import bootstrap
    from .research import collect
    from .training import resolve_model

    if spec.kind == "dataset" and (spec.world or spec.build_mode == "auto") and not (root / "identity.json").exists():
        write_json(root / "identity.json", {"candidates": [{"name": spec.character, "world": spec.world,
                   "aliases": spec.aliases, "description": "当前角色页登记的身份"}], "selected": 0})
    if spec.kind == "dataset" and spec.build_mode == "auto":
        from .catalog import Catalog, load_json
        from .dataset_versions import parent_context

        snapshot = root / "parent-context.json"
        if snapshot.exists():
            context = load_json(snapshot)
        else:
            context = parent_context(Catalog(task.registry), spec)
            write_json(snapshot, context)
        if not (root/"source-splits.json").exists():
            write_json(root/"source-splits.json", context["groups"])
    search = None
    if spec.supplement_web:
        def search():
            return OpenAIBackend(root / "api", spec, model=spec.search_model)
        if spec.search_policy != "gaps":
            search = search()
    if spec.use_role_pack:
        from .roles import collect_pack

        value = collect_pack(root, spec)
    else:
        value = collect(root, spec, task.teacher, search)
    blueprint = build_blueprint(value, spec)
    write_json(root / "dataset-blueprint.json", blueprint)
    ready = value["ready"] and blueprint["ready"]
    artifacts = {"research": "research.json", "splits": "source-splits.json", "blueprint": "dataset-blueprint.json"}
    if spec.kind == "dataset":
        artifacts["identity"] = "identity.json"
    if spec.kind == "dataset" and spec.build_mode == "auto":
        artifacts["parent_context"] = "parent-context.json"
    model = {}
    if ready and spec.kind != "dataset":
        model = resolve_model(root, spec)
        artifacts["model"] = "model.json"
        bootstrap(root, spec, task.teacher)
        artifacts.update(
            corpus="corpus-ready.json",
            development="evaluation/development.jsonl",
            heldout="evaluation/heldout.jsonl",
        )
        artifacts["corpus_inputs"] = "corpus-inputs.json"
    # Approval binds original bytes, normalized text and every evidence package.
    for directory in ("sources", "evidence"):
        for path in (root / directory).rglob("*"):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                artifacts[relative] = relative
    return StageResult(
        stage=stage,
        summary={
            "coverage": value["coverage"],
            "gaps": value["gaps"],
            "sources": len(value["documents"]),
            "failures": value["failures"],
            "conflicts": value["conflicts"],
            "curriculum_version": blueprint["version"],
            "curriculum_gaps": blueprint["gaps"],
            "base_model": {k: model[k] for k in ("path", "template", "revision") if k in model},
            "api_usage": task.teacher.usage(),
        },
        artifacts=artifacts,
        quality_passed=ready,
    )


def dialogues_stage(task):
    root, stage, spec = task.root, task.stage, task.spec
    from .dataflow import bootstrap, generate_dataset

    extra = {}
    if spec.kind == "dataset" and stage == "pilot":
        bootstrap(root, spec, task.teacher)
        extra = {key: path for key, path in (
            ("corpus", "corpus-ready.json"), ("corpus_inputs", "corpus-inputs.json"),
            ("development", "evaluation/development.jsonl"), ("heldout", "evaluation/heldout.jsonl")
        )}

    value = generate_dataset(root, spec, task.teacher, pilot=stage == "pilot")
    if stage == "dataset":
        from .datasets import split_records

        split_records(root)
    return StageResult(
        stage=stage,
        summary=value,
        artifacts={
            "dialogues": "pilot.jsonl" if stage == "pilot" else "dialogues.jsonl",
            **extra,
            **({"question_audit": f"{stage}-question-audit.json"} if (root / f"{stage}-question-audit.json").is_file() else {}),
            **(
                {"records": "records.jsonl", "train": "train.jsonl", "validation": "validation.jsonl"}
                if stage == "dataset"
                else {}
            ),
        },
    )


def prepare_stage(task):
    root, stage, spec = task.root, task.stage, task.spec
    from persona_data.loom.store import write_json

    from .catalog import Catalog, load_json
    from .training import prepare

    catalog = Catalog(task.registry)
    if spec.kind == "training":
        from .datasets import checked_paths, materialize_protocol, materialize_records
        from .training import resolve_model
        data = catalog.dataset(spec.role_id, spec.dataset_id)
        with checked_paths(data) as paths:
            materialize_protocol(root, data, paths)
            materialize_records(root, paths)
        resolve_model(root,spec)
    base = load_json(root / "model.json")
    intent = root / "branch-intent.json"
    parent = catalog.version(spec.role_id, spec.parent_version, verify=True) if spec.parent_version else None
    if parent and parent["base"]["sha256"] != base["sha256"]:
        raise ValueError("父模型与已登记底座指纹不同。")
    if not intent.exists():
        head = catalog.branches(spec.role_id, base["sha256"]).get(spec.branch)
        write_json(
            intent,
            {
                "branch": spec.branch,
                "expected": spec.parent_version if head and parent else None,
                "parent": None if not parent else {k: parent[k] for k in ("id", "adapter", "files")},
            },
        )
    value = prepare(root, spec)
    return StageResult(
        stage=stage,
        summary=value,
        artifacts={
            "branch_intent": "branch-intent.json",
            **({"base":"model.json","dataset_origin":"dataset-origin.json"} if spec.kind=="training" else {}),
            "preparation": "preparation.json",
            "native_yaml": str(Path(value["native_yaml"]).relative_to(root)),
            "dataset": "dataset/manifest.json",
            "development_protocol": "protocol-development/manifest.json",
            "heldout_protocol": "protocol-heldout/manifest.json",
            "labels": str((Path(value["prepared"]) / "labels.json").relative_to(root)),
            "prepared": str((Path(value["prepared"]) / "manifest.json").relative_to(root)),
            "preflight": str((Path(value["checked"]) / "manifest.json").relative_to(root)),
        },
    )


def train_stage(task):
    root, stage, spec, registry, row = task.root, task.stage, task.spec, task.registry, task.row
    from .training import train

    prepared = registry.artifact_directory(row, "prepare")
    if spec.parent_version:
        from .catalog import Catalog, load_json

        parent = Catalog(registry).version(spec.role_id, spec.parent_version, verify=True)
        if parent["files"] != load_json(prepared / "branch-intent.json")["parent"]["files"]:
            raise ValueError("父 LoRA 与预检时的指纹不同。")
    value = train(root, spec, prepared_root=prepared)
    return StageResult(
        stage=stage,
        summary=value,
        artifacts={
            "model": "selected-model.json",
            "training": "training/manifest.json",
            "reload": "reload/manifest.json",
        },
    )


def evaluate_stage(task):
    root, stage, spec, registry = task.root, task.stage, task.spec, task.registry
    from .evaluation import evaluate

    if spec.suite_id:
        from .suite_runner import evaluate_suite
        value = evaluate_suite(task)
    else:
        value = evaluate(root, spec, task.teacher, registry)
    return StageResult(
        stage=stage,
        summary=value,
        artifacts={"evaluation": "evaluation-report.json", **(
            {"protocol": f"protocol-{spec.suite_split}/manifest.json", "responses": f"result-{spec.suite_split}/manifest.json"}
            if spec.suite_id and spec.suite_split not in {"A","B"} else
            {"responses": "cross-inference/responses.jsonl", "reviews":"cross-reviews.jsonl","score":"cross-score.json"}
            if spec.suite_id else {})},
        quality_passed=value["quality_passed"],
    )


def package_stage(task):
    root, stage, registry, row = task.root, task.stage, task.registry, task.row
    from .publishing import package

    value = package(
        root,
        prepared_root=registry.artifact_directory(row, "prepare"),
        trained_root=registry.artifact_directory(row, "train"),
    )
    return StageResult(
        stage=stage,
        summary={
            "files": value["files"],
            "quality_passed": value["quality_passed"],
            "publication": "确认后在本地完成。上传需要另行选择目标与版本。",
        },
        artifacts={"manifest": "release/manifest.json"},
    )


def publish_stage(task):
    root, stage = task.root, task.stage
    from .publishing import upload

    value = upload(
        root,
        PublishSpec.model_validate_json((root / "publish-target.json").read_text()),
        token=os.environ.get("HF_TOKEN"),
    )
    return StageResult(stage=stage, summary=value, artifacts={"publication": "publication.json"})


LAYERS = (
    Layer("信息配置输入层", {"identify": identify_stage}),
    DatabaseLayer(
        "数据库生成层", {"research": research_stage, "pilot": dialogues_stage, "dataset": dialogues_stage}
    ),
    Layer("后训练层", {"prepare": prepare_stage, "train": train_stage}),
    Layer("测评层", {"evaluate": evaluate_stage}),
    Layer("最终结论和资源输出层", {"package": package_stage, "publish": publish_stage}),
)
BY_STAGE = {stage: layer for layer in LAYERS for stage in layer.stages}


def execute(registry, run_id):
    row = registry.verify(run_id)
    task = TaskContext(
        registry, row, RunSpec.stored(row["spec"]), registry.directory(run_id), row["stage_name"]
    )
    return BY_STAGE[task.stage].execute(task)
