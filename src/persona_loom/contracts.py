from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunSpec(Strict):
    role_id: str = ""
    teacher_backend: Literal["codex", "openai"] = "codex"
    dataset_id: str = ""
    use_role_pack: bool = False
    branch: str = Field(default="main", min_length=1, max_length=80, pattern=r"^[\w.-]+$")
    parent_version: str = ""
    evaluation_version: str = ""
    comparison_version: str = ""
    character: str = Field(min_length=1)
    world: str = ""
    aliases: list[str] = Field(default_factory=list)
    language: str = "zh"
    canon_cutoff: str = "以确认的资料范围为准"
    interlocutor: str = "新认识的聊天对象"
    model: str = Field(min_length=1)
    revision: str = "main"
    template: str = ""
    sources: list[str] = Field(default_factory=list)
    supplement_web: bool = True
    teacher_model: str = Field(default="gpt-6.1-sol", min_length=1)
    search_model: str = Field(default="gpt-4.1", min_length=1)
    search_rounds: int = Field(default=2, ge=1, le=10)
    max_pages: int = Field(default=40, ge=1, le=500)
    train_count: int = Field(default=200, ge=1, le=100000)
    validation_count: int = Field(default=40, ge=1, le=20000)
    pilot_count: int = Field(default=12, ge=1, le=100)
    cutoff_len: int = Field(default=4096, ge=256)
    epochs: float = Field(default=2, gt=0, le=20)
    seed: int = 42
    request_limit: int = Field(default=10000, ge=1)
    token_limit: int = Field(default=20000000, ge=1)
    output_token_limit: int = Field(default=8192, ge=512)
    eval_cases_per_split: int = Field(default=20, ge=2, le=200)
    excluded_sources: list[str] = Field(default_factory=list)
    factory_root: str = ""
    training_python: str = ""

    @classmethod
    def stored(cls, data):
        return cls.model_validate({"teacher_backend": "openai", **data})

    @model_validator(mode="after")
    def valid(self):
        if not self.supplement_web and not self.sources and not self.dataset_id and not self.evaluation_version and not self.use_role_pack:
            raise ValueError("关闭联网补充时必须提供参考链接或本地资料。请补充可定位的角色设定或经历原文、标明角色说话人的对话，以及可独立留作验证和测评的其他来源。")
        if self.pilot_count > self.train_count:
            self.pilot_count = self.train_count
        return self


Stage = Literal["identify", "research", "pilot", "dataset", "prepare", "train", "evaluate", "package", "publish"]
STAGES = ["identify", "research", "pilot", "dataset", "prepare", "train", "evaluate", "package", "publish"]
STAGE_NAMES = dict(zip(STAGES, ["角色与检索计划", "资料与模型", "试样校准", "完整数据", "训练预检", "训练", "行为评测", "发布包", "上传"] ))


class StageResult(Strict):
    stage: Stage
    summary: dict
    artifacts: dict[str, str] = Field(default_factory=dict)
    quality_passed: bool | None = None


class ApprovalRecord(Strict):
    run_id: str
    stage: Stage
    fingerprint: str
    accepted_at: str
    actor: str = "user"


class PublishSpec(Strict):
    repo_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
    private: bool = True


def project_root():
    import sys
    checkout = Path(__file__).resolve().parents[2]
    if (checkout/"presets/roles.json").is_file():
        return checkout
    return Path(sys.prefix)/"share/persona-loom"


def default_home():
    import os
    return Path(os.environ.get("PERSONA_LOOM_HOME", str(project_root() / "workspace/app"))).expanduser().resolve()


def assets_root():
    import os
    return Path(os.environ.get("LLM_TRAINING_ASSETS", str(project_root().parent / "llm-training-assets"))).expanduser().resolve()
