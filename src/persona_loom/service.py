"""The CLI and Gradio call this same local, durable application service."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import uuid
from functools import cached_property
from pathlib import Path
from threading import Lock

from persona_data.loom.store import write_json
from .contracts import RunSpec, StageResult, PublishSpec, STAGES, STAGE_NAMES, project_root, assets_root
from .local_settings import KEYS, OPENAI_CREDENTIAL_REQUIRED, LocalSettings
from .state import RunStore, process_identity


GPU_STAGES = frozenset({"prepare", "train", "evaluate"})


class Workbench:
    def __init__(self, home):
        self.store = RunStore(home)
        from .catalog import Catalog
        self.catalog = Catalog(self.store)
        self.settings = LocalSettings(self.store.home)
        self._settings_lock = Lock()
        self.store.recover()

    @cached_property
    def workspace(self):
        from .role_workspace import RoleWorkspace
        return RoleWorkspace(self)

    @cached_property
    def preview(self):
        from .model_preview import ModelPreview

        return ModelPreview(self)

    def recover_builds(self):
        self.store.recover()
        with self.store.db() as db:
            ids = [r[0] for r in db.execute("""SELECT id FROM runs WHERE status IN ('pending','interrupted')
                AND json_extract(spec,'$.kind')='dataset' AND json_extract(spec,'$.build_mode')='auto'""")]
        for rid in ids:
            try:
                self.start(rid, recover_only=True)
            except (ValueError, RuntimeError, OSError) as exc:
                with self.store.db() as db:
                    db.execute("UPDATE runs SET status='failed',error=? WHERE id=? AND status IN ('pending','interrupted')",
                               (self.redact(str(exc)),rid))

    def close(self):
        if "preview" in vars(self):
            self.preview.close()

    def gpu_usage(self):
        from lf_tools.artifacts import gpu_lock_owner

        owner = gpu_lock_owner(assets_root() / "artifacts/gpu.lock")
        if owner is None:
            return None
        with self.store.db() as db:
            row = db.execute("SELECT id,stage FROM runs WHERE pid=? AND status='running'", (owner,)).fetchone()
        if row:
            return f"显卡正在执行任务 {row['id'][:8]} 的「{STAGE_NAMES[STAGES[row['stage']]]}」。"
        try:
            command = Path(f"/proc/{owner}/cmdline").read_bytes().split(b"\0")
        except OSError:
            command = []
        if b"persona_loom.chat_worker" in command:
            return "本机试聊正在使用显卡，请先停止试聊。"
        return "另一项本机任务正在使用显卡。"

    def check_gpu(self, stage):
        if stage not in GPU_STAGES:
            return
        if "preview" in vars(self) and self.preview.status().phase == "starting":
            raise ValueError("本机正在加载试聊模型，请先停止试聊。")
        used = self.gpu_usage()
        if used:
            raise ValueError(used)

    def credentials(self, api_key="", hf_token=""):
        with self._settings_lock:
            self.settings.save(openai_api_key=api_key, hf_token=hf_token)
        return "已保存。 " + self.settings.status()

    def credential_status(self):
        try:
            return self.settings.status()
        except (ValueError, OSError) as exc:
            return str(exc) if isinstance(exc, ValueError) else "无法读取本地 API 配置。"

    def redact(self, text):
        secrets = [self.settings.from_environment(key) for key in KEYS]
        try:
            secrets.extend(self.settings.read().values())
        except (ValueError, OSError):
            pass
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[redacted]")
        return text

    def create_submission(self, spec, key, request_hash):
        import sqlite3
        if not key:
            return self.create(spec), True
        def existing():
            with self.store.db() as db:
                row = db.execute("SELECT request_hash,run FROM run_submissions WHERE role=? AND key=?",
                                 (spec["role_id"],key)).fetchone()
            if row and row[0] != request_hash:
                raise ValueError("提交标识已用于另一项操作。")
            return row[1] if row else None
        if previous := existing():
            return previous, False
        try:
            return self.create(spec, submission=(spec["role_id"],key,request_hash)), True
        except sqlite3.IntegrityError:
            if previous := existing():
                return previous, False
            raise

    def create(self, spec, parent_id=None, *, submission=None):
        if isinstance(spec, dict) and spec.get("kind") != "dataset" and spec.get("model", "") == "":
            model = self.settings.default_model()
            if model:
                spec = {**spec, "model": model}
        inputs = spec.model_dump(exclude_unset=True) if isinstance(spec, RunSpec) else dict(spec)
        role = self.catalog.resolve_role(inputs["character"], inputs.get("world", ""), role_id=inputs.get("role_id",""), create=True)
        inputs.update(role_id=role["id"])
        inputs.setdefault("world", role["world"])
        kind = inputs.get("kind", "pipeline")
        if kind in ("pipeline", "training") and not inputs.get("evaluation_version"):
            selected = self.catalog.training_dataset(role["id"], inputs.get("dataset_id", ""))
            if selected:
                inputs["dataset_id"] = selected
                if self.catalog.official_dataset(role["id"]):
                    inputs.setdefault("epochs", 1)
        if kind == "dataset" and inputs.get("build_mode") == "auto" and not inputs.get("parent_dataset_id"):
            inputs["parent_dataset_id"] = self.catalog.official_dataset(role["id"])
        for field in ("aliases","canon_cutoff","interlocutor"):
            if field in role:
                inputs.setdefault(field, role[field])
        if not inputs.get("model") and inputs.get("kind") != "dataset":
            inputs["model"] = self.settings.default_model() or str(assets_root() / "models/Qwen3.5-9B")
        from pathlib import PurePosixPath
        alias = PurePosixPath(inputs.get("model", ""))
        if alias.parts[:1]==("models",) and ".." not in alias.parts and (assets_root()/alias).is_dir():
            inputs["model"] = str((assets_root()/alias).resolve())
        if inputs.get("use_role_pack"):
            if not role.get("source_registry") or inputs.get("sources") or inputs.get("dataset_id"):
                raise ValueError("请选择带冻结资料包的角色，并单独使用该资料包。")
            inputs["supplement_web"] = False
        if "sources" not in inputs and "source_entries" not in inputs and not any(
            inputs.get(key) for key in ("dataset_id", "use_role_pack", "evaluation_version")
        ):
            inputs["sources"] = self.catalog.reference_sources(role["id"])
        if inputs.get("dataset_id"):
            dataset = self.catalog.dataset(role["id"],inputs["dataset_id"])
            inputs.update(train_count=dataset["counts"]["train"],validation_count=dataset["counts"]["validation"],supplement_web=False)
        if inputs.get("evaluation_version"):
            v = self.catalog.version(role["id"],inputs["evaluation_version"],verify=True)
            if not (inputs.get("dataset_id") or inputs.get("suite_id")) or inputs.get("parent_version"):
                raise ValueError("独立测评需选择冻结题集。")
            inputs.update(model=v["base"]["path"],template=v["base"]["template"])
            if inputs.get("comparison_version"):
                other = self.catalog.version(role["id"],inputs["comparison_version"],verify=True)
                if other["id"] == v["id"] or other["base"]["sha256"] != v["base"]["sha256"]:
                    raise ValueError("请选择同角色同底座的另一个对照版本。")
        if inputs.get("parent_version"):
            v = self.catalog.version(role["id"],inputs["parent_version"],verify=True)
            if Path(inputs["model"]).expanduser().resolve() != Path(v["base"]["path"]).resolve():
                from lf_tools.models import identify
                if identify(inputs["model"])["sha256"] != v["base"]["sha256"]:
                    raise ValueError("父 LoRA 与目标底座指纹不同。")
        if inputs.get("kind") == "training" and not inputs.get("dataset_id"):
            raise ValueError("后训练需要已审核的数据集。")
        if inputs.get("kind") == "evaluation":
            if not inputs.get("evaluation_version") or not inputs.get("suite_id"):
                raise ValueError("请选择模型版本和测评集。")
            self.workspace.suites.check_split(role["id"], inputs["suite_id"], inputs.get("suite_split"))
        spec = RunSpec.model_validate(inputs)
        run_id = self.store.create(spec, parent_id, submission=submission)
        if spec.parent_version:
            base_key = v["base"]["sha256"]
            current_head = self.catalog.branches(spec.role_id,base_key).get(spec.branch)
            write_json(self.store.directory(run_id)/"branch-intent.json",{
                "branch":spec.branch,"expected":spec.parent_version if current_head else None,
                "parent":{k:v[k] for k in ("id","adapter","files")}})
        return run_id

    def start(self, run_id, *, recover_only=False):
        row = self.store.get(run_id)
        stage = row["stage_name"]
        spec = RunSpec.stored(row["spec"])
        if stage in ("prepare", "train") and not spec.evaluation_version:
            rid = spec.role_id or self.catalog.role_for_spec(row["spec"])
            if self.catalog.training_dataset(rid, spec.dataset_id) != spec.dataset_id:
                raise ValueError("旧任务未绑定当前正式训练集，请新建训练任务。")
        self.check_gpu(stage)
        needs_generation = stage == "evaluate" or (not spec.dataset_id and stage in {"identify", "research", "pilot", "dataset"})
        needs_openai = (needs_generation and spec.teacher_backend == "openai") or (
            stage == "research" and spec.supplement_web and not spec.dataset_id)
        needs_hf = stage == "publish" or (spec.kind != "dataset" and stage in {"research", "prepare"})
        credentials = self.settings.effective() if needs_openai or needs_hf else {}
        discovery_optional = (spec.build_mode == "auto" and spec.search_policy == "gaps" and spec.teacher_backend == "codex")
        if needs_openai and not discovery_optional and not credentials["openai_api_key"]:
            raise ValueError(OPENAI_CREDENTIAL_REQUIRED)
        if stage == "publish" and ("publication" not in row["results"].get("package",{}).get("result",{}).get("artifacts",{})
                                   or not (self.store.directory(run_id)/"publish-target.json").is_file()):
            raise ValueError("发布前必须确认目标、版本和文件清单。")
        lease = self.store.claim(run_id, recover_only=True) if recover_only else self.store.claim(run_id)
        root = self.store.directory(run_id)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(project_root() / "src"), str(project_root() / "tool/src")])
        env.update(PYTHONUNBUFFERED="1", PERSONA_LOOM_PROCESS_GROUP="1")
        for name in (*KEYS.values(), "HUGGING_FACE_HUB_TOKEN"):
            env.pop(name, None)
        if needs_openai:
            env["OPENAI_API_KEY"] = credentials["openai_api_key"]
        if needs_hf and credentials["hf_token"]:
            env["HF_TOKEN"] = credentials["hf_token"]
        try:
            with (root / "worker.log").open("a") as log:
                subprocess.Popen([sys.executable, "-m", "persona_loom.worker", str(self.store.home), run_id, lease],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        except Exception:
            self.store.fail(run_id, lease, "Worker could not start")
            raise
        return self.store.get(run_id)

    def cancel(self, run_id):
        row = self.store.get(run_id)
        if row["status"] != "running":
            raise ValueError("任务当前未运行。")
        if not row["pid"]:
            raise ValueError("任务正在启动，请稍后再取消。")
        if process_identity(row["pid"]) != row["process_start"]:
            self.store.recover()
            return "任务已中断。"
        if os.getpgid(row["pid"]) != row["pid"]:
            raise ValueError("Worker process group does not match recorded identity")
        os.killpg(row["pid"], signal.SIGTERM)
        return "已请求取消；正在终止本任务子进程并保留已完成产物。"

    def replace_pending_result(self, run_id, result):
        fingerprint = self.store.fingerprint(run_id, result)
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,stage FROM runs WHERE id=?", (run_id,)).fetchone()
            from .contracts import STAGES
            if row["status"] != "awaiting_approval" or STAGES[row["stage"]] != result.stage:
                raise ValueError("只能调整当前待确认的结果。")
            db.execute("UPDATE results SET result=?,fingerprint=? WHERE run_id=? AND stage=?",
                       (result.model_dump_json(), fingerprint, run_id, result.stage))
        return fingerprint

    def choose_character(self, run_id, index):
        row = self.store.get(run_id)
        if row["stage_name"] != "identify" or row["status"] != "awaiting_approval":
            raise ValueError("角色选择阶段已经结束。")
        root = self.store.directory(run_id)
        identity = json.loads((root / "identity.json").read_text())
        index = int(index)
        if index < 0 or index >= len(identity["candidates"]):
            raise ValueError("请选择有效的候选序号。")
        identity["selected"] = index
        write_json(root / "identity.json", identity)
        result = StageResult.model_validate(row["results"]["identify"]["result"])
        result.summary = identity
        return self.replace_pending_result(run_id, result)

    def set_publication(self, run_id, spec):
        row = self.store.get(run_id)
        if row["stage_name"] != "package" or row["status"] != "awaiting_approval":
            raise ValueError("请先完成评测和发布包准备。")
        specification = PublishSpec.model_validate(spec)
        root = self.store.directory(run_id)
        write_json(root / "publish-target.json", specification)
        result = StageResult.model_validate(row["results"]["package"]["result"])
        result.summary["publication"] = specification.model_dump()
        result.artifacts["publication"] = "publish-target.json"
        return self.replace_pending_result(run_id, result)

    def approve(self, run_id, fingerprint, *, actor="user"):
        row = self.store.get(run_id)
        root = self.store.directory(run_id)
        if row["stage_name"] == "identify":
            if json.loads((root / "identity.json").read_text())["selected"] is None:
                raise ValueError("请先选择角色候选。")
        if row["stage_name"] == "research":
            result = row["results"].get("research", {}).get("result", {})
            if "blueprint" in result.get("artifacts", {}):
                blueprint = json.loads((root / result["artifacts"]["blueprint"]).read_text())
                blockers = [g for g in blueprint["gaps"] if g["blocking"]]
                if not blueprint["ready"]:
                    raise ValueError("请先补充语料并修订资料阶段。" + "；".join(
                        f"{g['split']} · {g['needed_source']}" for g in blockers[:3]))
            if not json.loads((root / "research.json").read_text())["ready"]:
                raise ValueError("资料缺口尚未解决，请补充资料创建新版本。")
        stage, spec = row["stage_name"], row["spec"]
        commit = None
        if stage == "dataset" and not spec.get("dataset_id"):
            from .datasets import run_dataset, put_dataset
            value = run_dataset(self.catalog,row,fingerprint)
            commit = lambda db: put_dataset(db,value)
        elif stage == "train":
            from .catalog import from_training, approve_version, load_json
            value = from_training(self.catalog,row)
            if not value["dataset"] and "dataset" in row["approvals"]:
                for ds in self.catalog.datasets(value["role"]):
                    if ds["approval"] == row["approvals"]["dataset"]["fingerprint"]:
                        value["dataset"] = ds["id"]
                        break
            intent = self.store.artifact_directory(row,"prepare") / "branch-intent.json"
            expected = load_json(intent)["expected"] if intent.exists() else None
            commit = lambda db: approve_version(db,value,spec.get("branch","main"),expected)
        elif stage == "evaluate":
            from .model_actions import assessment
            from .catalog import put_assessment
            value = assessment(self.catalog,row)
            commit = lambda db: put_assessment(db,value)
        local_end = stage == "package" and "publication" not in row["results"][stage]["result"]["artifacts"]
        terminal = {"dataset": "dataset", "training": "train", "evaluation": "evaluate"}.get(spec.get("kind"))
        return self.store.approve(run_id,fingerprint,on_commit=commit,actor=actor,
                                  terminal=stage == terminal or local_end or bool(stage=="evaluate" and spec.get("evaluation_version")))

    def revise(self, run_id, updates):
        from .revision import revise_run

        row = self.store.get(run_id)
        if not isinstance(updates,dict):
            raise ValueError("修订内容必须是 JSON 对象。")
        if updates.get("dataset_id"):
            rid = self.catalog.role_for_spec(row["spec"])
            self.catalog.training_dataset(rid, updates["dataset_id"])
            data = self.catalog.dataset(rid,updates["dataset_id"])
            updates = {**updates,"train_count":data["counts"]["train"],"validation_count":data["counts"]["validation"],
                       "supplement_web":False,"use_role_pack":False}
        if row["spec"].get("evaluation_version"):
            raise ValueError("请从模型版本新建独立测评；中断的测评可直接恢复。")
        if row["spec"].get("role_id") and {"character","world","role_id"} & updates.keys():
            self.catalog.resolve_role(updates.get("character",row["spec"]["character"]),
                updates.get("world",row["spec"]["world"]),role_id=row["spec"]["role_id"])
        return revise_run(self.store, run_id, updates)

    def accept_quality(self, run_id, accepted):
        row = self.store.get(run_id)
        if row["stage_name"] != "evaluate" or row["status"] != "awaiting_approval":
            raise ValueError("请在行为评测完成后、确认进入发布包阶段前记录试用结论。")
        from persona_data.models import now
        root = self.store.directory(run_id)
        value = {"accepted": bool(accepted), "actor": "user", "at": now(),
                 "evaluation_fingerprint": row["results"]["evaluate"]["fingerprint"]}
        write_json(root / "user-acceptance.json", value)
        result = StageResult.model_validate(row["results"]["evaluate"]["result"])
        result.summary["user_accepted"] = bool(accepted)
        result.artifacts["user_acceptance"] = "user-acceptance.json"
        return self.replace_pending_result(run_id, result)

    def dataset_design(self, run_id="", *, role_id=""):
        """Inspect the frozen design, or preview what the current evidence supports."""
        from .curriculum import build_blueprint
        if not run_id:
            if not role_id:
                raise ValueError("请选择一项任务，或用 --role 指定角色 ID 查看起步补料清单。")
            role = self.catalog.role(role_id)
            # This is a local planning view. No backend, model or source retrieval is started.
            spec = RunSpec(character=role["name"], world=role["world"], aliases=role.get("aliases", []),
                           model="未选定", canon_cutoff=role.get("canon_cutoff", "以确认的资料范围为准"))
            return {"mode": "preparation", "blueprint": build_blueprint({}, spec)}
        if role_id:
            self.catalog.check_run(role_id, run_id)
        row = self.store.get(run_id)
        root = self.store.artifact_directory(row, "research")
        frozen = root / "dataset-blueprint.json"
        if frozen.is_file():
            view = {"mode": "frozen", "blueprint": json.loads(frozen.read_text())}
        else:
            report = root / "research.json"
            data = json.loads(report.read_text()) if report.is_file() else {}
            view = {"mode": "preview", "blueprint": build_blueprint(data, RunSpec.stored(row["spec"]))}
        if view["blueprint"]["ready"]:
            from persona_data.loom.store import read_rows
            from .curriculum import design_slot
            from .dataflow import required_training_facts

            book = view["blueprint"]
            cases = []
            if view["mode"] == "frozen":
                for split in ("development", "heldout"):
                    path = root / "evaluation" / f"{split}.jsonl"
                    if path.is_file():
                        cases.extend(read_rows(path))
            required = required_training_facts(cases, book["targets"]["train"])
            view["sample_cards"] = [
                {"split": split, "index": i, **design_slot(book, split, i, required_facts=required)}
                for split, count in (("train", min(12, row["spec"].get("pilot_count", 12))), ("validation", 2))
                for i in range(min(count, book["targets"][split]))
            ]
        for stage in ("dataset", "pilot"):
            audit = self.store.artifact_directory(row, stage) / f"{stage}-question-audit.json"
            if audit.is_file():
                view["question_audit"] = json.loads(audit.read_text())
                break
        return view

    def estimate(self, run_id):
        """Transparent workload estimates; these are neither quotations nor guaranteed usage."""
        row = self.store.get(run_id)
        spec = RunSpec.stored(row["spec"])
        stage = row["stage_name"]
        count = spec.pilot_count if stage == "pilot" else max(0,spec.train_count-spec.pilot_count)+spec.validation_count
        if stage in {"pilot","dataset"}:
            message = (f"本阶段计划处理约 {count} 段对话。每题最多 3 次出题与独立审题，"
                       "语义查重每次最多比对 8 道相关题，同一事实对应多题时分批检查。"
                       "通过后生成 1–12 轮对话，至多尝试 3 次候选。实际调用受缓存、审核重试和预算影响。")
            if spec.dataset_id:
                message = "本阶段读取已审核数据集和已有回执，无需重新生成。"
        elif stage == "evaluate":
            if spec.suite_id:
                suite = self.workspace.suites.check_split(spec.role_id,spec.suite_id,spec.suite_split)
                message = f"本轮评测《{suite['name']}》{spec.suite_split} 分区，共 {suite['counts'][spec.suite_split]} 题。"
            else:
                message = f"本轮 {2*spec.eval_cases_per_split} 场行为评测；如有历史模型，追加 {spec.eval_cases_per_split} 场同题对照。每场一次语义审核，传输最多重试 3 次。"
        elif stage == "research":
            message = f"最多 {spec.search_rounds if spec.supplement_web else 0} 轮搜索、读取 {spec.max_pages} 个来源。按原文长度分块提取，费用取决于取得的文本。"
        else:
            message = "此阶段按页面展示的输入与结果执行。"
        return message + f" 本轮上限：{spec.request_limit} 次 API 请求，{spec.token_limit:,} tokens（含未结算预留）。"

    def history(self):
        root = assets_root()
        items = []
        source = project_root().parent / "llama-factory/project/state/current-model.json"
        if not source.exists():
            source = project_root() / "presets/legacy-factory/state/current-model.json"
        if source.exists():
            value = json.loads(source.read_text())
            items.append({"name": value["version"], "kind": "current_usage_pointer", "path": value["adapter_path"],
                          "quality": value.get("promotion_basis", "unknown"), "publication": value.get("publication")})
        for path in sorted((root / "artifacts/releases").glob("*")):
            if path.is_dir():
                report = next((p for p in [path / "REPORT.md", path / "README.md"] if p.exists()), None)
                items.append({"name": path.name, "kind": "historical_release", "path": str(path),
                              "report": str(report) if report else None, "quality": "保留原报告结论；未重新认证"})
        return items

    def chat(self, run_id, messages):
        root = self.store.directory(run_id)
        row = self.store.verify(run_id)
        trained = self.store.artifact_directory(row, "train")
        prepared = self.store.artifact_directory(row, "prepare")
        selected = json.loads((trained / "selected-model.json").read_text())
        preparation = json.loads((prepared / "preparation.json").read_text())
        return self.chat_selected(root,selected,RunSpec.stored(row["spec"]),preparation["method"],messages)

    def chat_selected(self,root,selected,spec,method,messages):
        from lf_tools.artifacts import gpu_lock
        from .training import resolve_factory, environment
        from .chat_worker import validate_history
        validate_history(messages)
        factory, python = resolve_factory(spec)
        directory = root / "chats" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        write_json(directory / "request.json", {"model": selected, "messages": messages,
                    "quantization_bit": 4 if method == "qlora" else None})
        with gpu_lock(assets_root() / "artifacts/gpu.lock"), (directory / "chat.log").open("w") as log:
            from lf_tools import artifacts
            subprocess.run([str(python), "-m", "persona_loom.chat_worker", str(directory)],
                           env=environment(factory), stdout=log, stderr=subprocess.STDOUT, check=True,
                           pass_fds=(artifacts._GPU_LOCK_FD,))
        response = json.loads((directory / "response.json").read_text())
        if "invalid" in response:
            raise ValueError(response["invalid"])
        return response["text"]
