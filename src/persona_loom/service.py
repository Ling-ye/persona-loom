"""The CLI and Gradio call this same local, durable application service."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from threading import Lock

from persona_data.loom.store import write_json
from .contracts import RunSpec, StageResult, PublishSpec, project_root, assets_root
from .local_settings import KEYS, LocalSettings
from .state import RunStore, process_identity


class Workbench:
    def __init__(self, home):
        self.store = RunStore(home)
        self.settings = LocalSettings(self.store.home)
        self._settings_lock = Lock()
        self.store.recover()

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

    def create(self, spec, parent_id=None):
        spec = RunSpec.model_validate(spec)
        return self.store.create(spec, parent_id)

    def start(self, run_id):
        row = self.store.get(run_id)
        stage = row["stage_name"]
        needs_openai = stage in {"identify", "research", "pilot", "dataset", "evaluate"}
        needs_hf = stage in {"research", "publish"}
        credentials = self.settings.effective() if needs_openai or needs_hf else {}
        if needs_openai and not credentials["openai_api_key"]:
            raise ValueError("请先在本地设置页或 api.local.json 填写 OpenAI API Key。")
        if stage == "publish" and not (self.store.directory(run_id) / "publish-target.json").exists():
            raise ValueError("发布前必须确认目标、版本和文件清单。")
        lease = self.store.claim(run_id)
        root = self.store.directory(run_id)
        write_json(root / "launch.json", {"lease": lease})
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

    def approve(self, run_id, fingerprint):
        row = self.store.get(run_id)
        root = self.store.directory(run_id)
        if row["stage_name"] == "identify":
            if json.loads((root / "identity.json").read_text())["selected"] is None:
                raise ValueError("请先选择角色候选。")
        if row["stage_name"] == "research":
            if not json.loads((root / "research.json").read_text())["ready"]:
                raise ValueError("资料缺口尚未解决，请补充资料创建新版本。")
        if row["stage_name"] == "package" and not (root / "publish-target.json").exists():
            raise ValueError("请先生成包含目标仓库的发布预览。")
        return self.store.approve(run_id, fingerprint)

    def revise(self, run_id, updates):
        from .revision import revise_run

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

    def estimate(self, run_id):
        """Transparent workload estimates; these are neither quotations nor guaranteed usage."""
        row = self.store.get(run_id)
        spec = RunSpec.model_validate(row["spec"])
        stage = row["stage_name"]
        count = spec.pilot_count if stage == "pilot" else max(0,spec.train_count-spec.pilot_count)+spec.validation_count
        if stage in {"pilot","dataset"}:
            message = f"本阶段计划处理约 {count} 段对话；按 1–12 轮、最多 3 次样本尝试估算，约 {count*3}–{count*73} 次逻辑调用；网络重试最多再乘 3。缓存命中会减少调用。"
        elif stage == "evaluate":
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
        from lf_tools.artifacts import gpu_lock
        from .training import resolve_factory, environment
        root = self.store.directory(run_id)
        row = self.store.verify(run_id)
        trained = self.store.artifact_directory(row, "train")
        prepared = self.store.artifact_directory(row, "prepare")
        selected = json.loads((trained / "selected-model.json").read_text())
        factory, python = resolve_factory(RunSpec.model_validate(row["spec"]))
        if not messages or any(m.get("role") != ("user" if i % 2 == 0 else "assistant")
                               or not isinstance(m.get("content"), str) for i,m in enumerate(messages)) or len(messages) % 2 != 1:
            raise ValueError("聊天只接受交替的 user/assistant 历史，以 user 结束。")
        directory = root / "chats" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        preparation = json.loads((prepared / "preparation.json").read_text())
        write_json(directory / "request.json", {"model": selected, "messages": messages,
                    "quantization_bit": 4 if preparation["method"] == "qlora" else None})
        with gpu_lock(assets_root() / "artifacts/gpu.lock"), (directory / "chat.log").open("w") as log:
            from lf_tools import artifacts
            subprocess.run([str(python), "-m", "persona_loom.chat_worker", str(directory)],
                           env=environment(factory), stdout=log, stderr=subprocess.STDOUT, check=True,
                           pass_fds=(artifacts._GPU_LOCK_FD,))
        return json.loads((directory / "response.json").read_text())["text"]
