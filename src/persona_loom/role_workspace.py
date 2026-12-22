"""Role-scoped operations shared by the localhost API, browser and CLI."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from .assessment_views import Assessments
from .base_models import base_choices
from .catalog import load_json
from .contracts import STAGE_NAMES, STAGES, Strict, assets_root
from .eval_suites import Suites
from .model_actions import continuation_branch
from .pilot_reader import pilot_cards
from .role_ui import SEARCH_MODELS, TEACHER_MODELS
from .source_library import Sources
from .task_panel import STATUS
from .version_tree import parents_by_id, render_tree, short_ids


class Submission(Strict):
    request_id: str = Field(default="", max_length=128)


class TeacherJob(Submission):
    teacher_backend: Literal["codex", "openai"] = "codex"
    teacher_model: str = Field(default_factory=lambda fields: TEACHER_MODELS[fields["teacher_backend"]][0])
    request_limit: int = Field(default=10000, ge=1)
    token_limit: int = Field(default=20000000, ge=1)


class DatasetJob(TeacherJob):
    build_mode: Literal["manual", "auto"] = "auto"
    parent_dataset_id: str | None = None
    search_policy: Literal["provided", "gaps", "off"] = "gaps"
    source_ids: list[str] = Field(min_length=1)
    excluded_sources: list[str] = Field(default_factory=list)
    search_model: str = SEARCH_MODELS[0]
    train_count: int = Field(default=200, ge=1, le=100000)
    validation_count: int = Field(default=40, ge=1, le=20000)
    pilot_count: int = Field(default=12, ge=1, le=100)
    eval_cases_per_split: int = Field(default=20, ge=2, le=200)
    search_rounds: int = Field(default=2, ge=1, le=10)
    max_pages: int = Field(default=40, ge=1, le=500)
    canon_cutoff: str = ""
    interlocutor: str = ""


class TrainingJob(Submission):
    dataset_id: str = ""
    base: str = ""
    parent_version: str = ""
    template: str = ""
    branch: str = ""
    epochs: float = Field(default=2, gt=0, le=20)
    effective_batch: int = Field(default=8, ge=1, le=1024)
    learning_rate: float = Field(default=5e-5, gt=0, le=1)
    lora_rank: int = Field(default=8, ge=1, le=256)
    lora_alpha: int = Field(default=16, ge=1, le=1024)
    cutoff_len: int = Field(default=4096, ge=256)


class EvaluationJob(TeacherJob):
    version_id: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)
    split: str = Field(min_length=1)


STAGE_PAGE = (
    dict.fromkeys(STAGES[:4], "dataset")
    | dict.fromkeys(STAGES[4:6], "training")
    | dict.fromkeys(STAGES[6:], "evaluation")
)


class RoleWorkspace:
    def __init__(self, work):
        self.work = work
        self.catalog = work.catalog
        self.sources = Sources(work.catalog)
        self.suites = Suites(work.catalog)
        self.assessments = Assessments(work.catalog, self.suites)

    def models(self, role):
        self.catalog.role(role)
        versions = self.catalog.versions(role)
        view = self.catalog.view(role)
        configured = self.work.settings.default_model() or str(assets_root() / "models/Qwen3.5-9B")
        bases, base, paths = base_choices(versions, configured, view.get("base"), assets=assets_root())
        labels = short_ids(versions)
        parents = parents_by_id(versions)
        items = []
        for v in versions:
            adapter = Path(v["adapter"]) / "adapter_config.json"
            config = load_json(adapter) if adapter.is_file() else {}
            items.append(
                {
                    "id": v["id"],
                    "label": labels[v["id"]],
                    "base": v["base"]["sha256"],
                    "parent": parents[v["id"]],
                    "created": v["created"],
                    "available": self.catalog.has_model_files(v),
                    "missing": v.get("missing", []),
                    "dataset": v.get("dataset"),
                    "rank": config.get("r"),
                    "alpha": config.get("lora_alpha"),
                    "status": v["status"],
                }
            )
        available = {v["id"]: v["available"] for v in items}
        trees = {
            key: render_tree(
                [v for v in versions if v["base"]["sha256"] == key],
                view.get("version"),
                lambda v: available[v["id"]],
            )
            for _, key in bases
        }
        return {
            "bases": [{"label": label, "id": key, "path": paths[key]} for label, key in bases],
            "base": base,
            "versions": items,
            "trees": trees,
            "view": view,
        }

    def create(self, role, job):
        profile = self.catalog.role(role)
        values = job.model_dump(exclude={"request_id"})
        if isinstance(job, DatasetJob):
            parent = job.parent_dataset_id
            if job.build_mode == "auto" and not parent:
                parent = self.catalog.official_dataset(role) or parent
            if parent is None and job.build_mode == "auto":
                versions = self.catalog.datasets(role)
                parent = versions[0]["id"] if versions else ""
            if parent:
                self.catalog.dataset(role, parent)
                if job.build_mode != "auto":
                    raise ValueError("增量构建需要自动模式。")
            values["parent_dataset_id"] = parent or ""
            entries = self.sources.inputs(role, values.pop("source_ids"))
            guides = any(e["kind"] == "guidance" for e in entries)
            if job.search_policy == "off" and all(e["kind"] == "guidance" for e in entries):
                raise ValueError("关闭联网补充时请提供可读取的原文。")
            packed = any(e["kind"] == "pack" for e in entries)
            if packed and len(entries) != 1:
                raise ValueError("已审核角色资料包需要单独采集。")
            values.update(
                kind="dataset",
                model="",
                source_entries=entries,
                sources=[e["value"] for e in entries if e["kind"] in {"file", "directory", "url"}],
                use_role_pack=packed,
                supplement_web=not packed and (job.search_policy == "gaps" or (job.search_policy == "provided" and guides)),
            )
            for field in ("canon_cutoff", "interlocutor"):
                if not values[field]:
                    del values[field]
        elif isinstance(job, TrainingJob):
            values["dataset_id"] = self.catalog.training_dataset(role, job.dataset_id)
            if "epochs" not in job.model_fields_set and self.catalog.official_dataset(role):
                values["epochs"] = 1
            if not values["dataset_id"]:
                raise ValueError("请选择已审核的数据集。")
            base = values.pop("base")
            models = self.models(role)
            options = {b["id"]: b["path"] for b in models["bases"]}
            if job.parent_version:
                parent = self.catalog.version(role, job.parent_version)
                if base and base not in (parent["base"]["sha256"], parent["base"]["path"]):
                    raise ValueError("父版本不属于当前底座。")
                base = parent["base"]["path"]
                values["template"] = parent["base"]["template"]
                values["branch"] = job.branch or continuation_branch(self.catalog, parent)
            else:
                base = options.get(base, base) or options[models["base"]]
                values["branch"] = job.branch or "main"
            values.update(kind="training", model=base, supplement_web=False)
        else:
            self.suites.check_split(role, job.suite_id, job.split)
            values.update(
                kind="evaluation",
                evaluation_version=values.pop("version_id"),
                suite_split=values.pop("split"),
                supplement_web=False,
            )
        request = {"role_id": role, "character": profile["name"], "world": profile["world"], **values}
        # A replay uses the original selection, including any automatically allocated branch.
        from persona_data.models import digest

        ident, fresh = self.work.create_submission(request, job.request_id, digest(job.model_dump()))
        if fresh:
            try:
                self.work.start(ident)
            except (ValueError, RuntimeError) as exc:
                with self.work.store.db() as db:
                    db.execute(
                        "UPDATE runs SET error=? WHERE id=? AND status='pending'",
                        (self.work.redact(str(exc)), ident),
                    )
        return self.run(role, ident)

    def jobs(self, role):
        return [
            {
                **brief,
                "stage_name": STAGES[brief["stage"]],
                "page": STAGE_PAGE[STAGES[brief["stage"]]],
                "label": STAGE_NAMES[STAGES[brief["stage"]]] + " · " + STATUS[brief["status"]],
            }
            for brief in self.catalog.runs(role)
        ]

    def run(self, role, ident):
        row = self.catalog.check_run(role, ident)
        stage = row["stage_name"]
        result = row["results"].get(stage, {})
        root = self.work.store.directory(ident)
        summary = result.get("result", {}).get("summary", {})
        out = {
            "id": ident,
            "stage": stage,
            "page": STAGE_PAGE[stage],
            "kind": row["spec"].get("kind", "pipeline"),
            "automatic": row["spec"].get("build_mode") == "auto",
            "label": STAGE_NAMES[stage],
            "status": row["status"],
            "state_label": STATUS[row["status"]],
            "error": self.work.redact(row["error"]) if row["error"] else "",
            "fingerprint": result.get("fingerprint"),
            "source_ids": [e["id"] for e in row["spec"].get("source_entries", [])],
            "dataset": row["spec"].get("dataset_id"),
            "version": row["spec"].get("evaluation_version"),
            "suite": row["spec"].get("suite_id"),
            "split": row["spec"].get("suite_split"),
        }
        if stage == "identify":
            out["identity"] = summary
        if stage == "research":
            out["research"] = {
                k: summary.get(k) for k in ("coverage", "gaps", "failures", "conflicts", "curriculum_gaps")
            }
            out["ready"] = result.get("result", {}).get("quality_passed")
            if row["spec"].get("kind") == "dataset":
                out["label"] = "采集资料与证据"
        if stage in ("pilot", "dataset"):
            p = self.work.store.artifact_directory(row, "pilot")
            r = self.work.store.artifact_directory(row, "research")
            review_root = self.work.store.artifact_directory(row, stage) if stage == "dataset" else p
            full = stage == "dataset" and (review_root / "dialogues.jsonl").is_file()
            if not out["automatic"] and (full or (p / "pilot.jsonl").is_file()):
                out["pilot_html"] = pilot_cards(
                    review_root if full else p,
                    load_json(r / "research.json"),
                    load_json(r / "dataset-blueprint.json")
                    if (r / "dataset-blueprint.json").is_file()
                    else {},
                    full=full,
                )
            if stage == "dataset":
                out["summary"] = summary
                if (review_root / "build-report.json").is_file():
                    out["build_report"] = load_json(review_root / "build-report.json")
                audit = review_root / "dataset-question-audit.json"
                if audit.is_file():
                    checked = load_json(audit)
                    rejected = []
                    for slot in checked.get("slots", []):
                        reasons = [
                            reason
                            for attempt in slot.get("dialogue_rejections", [])
                            for reason in attempt["reasons"]
                        ]
                        reasons.extend(
                            reason
                            for screen in slot.get("screenings", [])
                            if not screen["accepted"]
                            for reason in screen.get("issues", [])
                        )
                        if reasons:
                            rejected.append({"slot": slot["slot"], "reasons": reasons})
                    out["audit"] = {
                        "coverage": checked.get("accepted_by_competency", {}),
                        "rejections": rejected,
                    }
                fp = row["approvals"].get("dataset", {}).get("fingerprint")
                out["dataset"] = out["dataset"] or next(
                    (d["id"] for d in self.catalog.datasets(role) if d["approval"] == fp), None
                )
        if stage in ("prepare", "train"):
            prepared = self.work.store.artifact_directory(row, "prepare") / "preparation.json"
            if prepared.is_file():
                receipt = load_json(prepared)
                out.update(
                    method=receipt["method"],
                    measurements=receipt["measurements"],
                    labels=load_json(Path(receipt["prepared"]) / "labels.json"),
                    yaml=Path(receipt["native_yaml"]).read_text(),
                )
            state_path = root / "training/adapter/trainer_state.json"
            live = root / "training/adapter/trainer_log.jsonl"
            if state_path.is_file():
                state = load_json(state_path)
                out.update(
                    step=state["global_step"],
                    best_eval_loss=state.get("best_metric"),
                    losses=state["log_history"],
                )
            elif live.is_file():
                import json

                losses = []
                for line in live.read_text(errors="replace").splitlines()[-120:]:
                    try:
                        losses.append(json.loads(line))
                    except ValueError:
                        pass
                out["losses"] = losses
            if "train" in row["approvals"]:
                out["version"] = self.work.store.artifact_directory(row, "train").name
        if stage == "evaluate" and (root / "cross-inference/run.json").is_file() and not result:
            progress = load_json(root / "cross-inference/run.json")
            out["progress"] = (
                "专项回答已保存，等待独立评审。"
                if progress.get("status") == "completed"
                else f"专项已记录 {progress.get('count', 0)} 轮原始回答。"
            )
        return out

    def approve(self, role, ident, fingerprint):
        row = self.catalog.check_run(role, ident)
        self.work.approve(ident, fingerprint)
        state = self.work.store.get(ident)
        # Crossing a page in an old full pipeline leaves the next operation explicitly pending.
        if state["status"] == "pending" and (
            STAGE_PAGE[state["stage_name"]] == STAGE_PAGE[row["stage_name"]]
        ):
            self.work.start(ident)
        return self.run(role, ident)
