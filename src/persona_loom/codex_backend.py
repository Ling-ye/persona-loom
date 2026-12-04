"""Use the existing ephemeral structured Codex transport with a task-wide call ledger."""

import json
import os
import shutil
import sys
from pathlib import Path

from persona_data.generator import CodexCLI
from persona_data.loom.store import write_json
from persona_data.models import AdapterError, Generation, digest

from .backend import MeteredBackend, OpenAIBackend
from .contracts import project_root


def skill_text(name):
    relative = Path("persona-" + name) / "SKILL.md"
    for folder in (project_root() / ".agents/skills", Path(sys.prefix) / "share/persona-loom/skills"):
        path = folder / relative
        if path.is_file():
            return path.read_text(encoding="utf-8")
    raise ValueError(f"缺少仓库技能 {relative}。")


class CodexBackend(MeteredBackend):
    def __init__(self, root, spec, stage):
        self.init_budget(root, spec)
        self.stage = stage
        config = Generation(
            command=os.environ.get("PERSONA_LOOM_CODEX_COMMAND"),
            model=spec.teacher_model,
            reasoning_effort=spec.codex_reasoning_effort,
            service_tier=spec.codex_service_tier,
            worker_profile="structured_v1",
            capacity_retries=0,
        )
        self.cli = CodexCLI(config, self.root / "codex")
        if not config.command and Path("/mnt/c/Windows").is_dir() and not self.cli.windows_bridge:
            bridge = shutil.which("codex.exe")
            if bridge and self.cli.check()["status"] != "configured":
                self.cli = CodexCLI(config.model_copy(update={"command": bridge}), self.root / "codex")
        self.config = self.cli.config
        self.guides = {n: skill_text(n) for n in ("evidence", "dialogue", "review")}
        self.identity = {
            "backend": "codex_cli",
            "model": config.model,
            "effort": config.reasoning_effort,
            **({"requested_service_tier": config.service_tier} if config.service_tier else {}),
            "external_tools": False,
            "worker_profile": config.worker_profile,
            "skills": {n: digest(t) for n, t in self.guides.items()},
        }
        from persona_data.loom.store import file_hash

        research = self.root.parent / "research.json"
        self.evidence_sha256 = file_hash(research) if research.is_file() else None
        self.last_receipt = None

    def generate(self, prompt, schema, *, search=False):
        if search:
            raise ValueError("请使用独立联网检索。")
        kind = "dialogue"
        if self.stage in {"research", "identify"}:
            kind = "evidence"
        elif self.stage == "evaluate" or any(
            word in schema.__name__ for word in ("Verdict", "Review", "Judgment")
        ):
            kind = "review"
        key = digest([self.identity, kind, prompt, schema.model_json_schema()])
        cache = self.root / "cache" / (key + ".json")
        binding = {
            "backend": "codex_cli",
            "model": self.config.model,
            "skill": kind,
            "skill_sha256": self.identity["skills"][kind],
            "input_sha256": digest(prompt),
            "evidence_sha256": self.evidence_sha256,
            "request": key,
        }
        if cache.is_file():
            self.last_receipt = {**binding, "cache_hit": True}
            return schema.model_validate_json(cache.read_text())
        with self._db() as db:
            rejected = db.execute(
                "SELECT 1 FROM calls WHERE request=? AND status='over_output_limit'", (key,)
            ).fetchone()
        if rejected:
            raise AdapterError("output_budget", "此请求已超过单次输出上限，请修订任务配置。")
        instruction = self.guides[kind].split("---", 2)[-1].split("通过 `persona-loom")[0].strip()
        task = instruction + "\n\n" + prompt
        ident = self._reserve(key, task + json.dumps(schema.model_json_schema(), ensure_ascii=False))
        status = "error"
        try:
            result = self.cli.generate(task, schema)
            status = "returned"
        finally:
            receipt = self.cli.last_receipt or {}
            self.last_receipt = {**receipt, **binding}
            usage = receipt.get("usage")
            total = sum(r["input_tokens"] + r["output_tokens"] for r in usage) if usage else None
            exceeded = bool(usage and sum(r["output_tokens"] for r in usage) > self.spec.output_token_limit)
            if exceeded:
                status = "over_output_limit"
            if receipt.get("cache_hit"):
                total = 0
            with self._db() as db:
                db.execute(
                    "UPDATE calls SET actual=?,status=?,receipt=? WHERE id=?",
                    (total, status, json.dumps(self.last_receipt), ident),
                )
        if exceeded:
            raise AdapterError("output_budget", "Codex 输出超过单次 token 上限，未接纳。")
        write_json(cache, result)
        return result


def teacher(root, spec, stage):
    if spec.teacher_backend == "openai":
        return OpenAIBackend(root, spec)
    return CodexBackend(root, spec, stage)
