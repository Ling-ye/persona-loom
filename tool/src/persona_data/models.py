from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator


def now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: Any) -> str:
    if not isinstance(value, (str, bytes)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def canonical(url: str) -> str:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if host in {"twitter.com", "www.twitter.com", "www.x.com", "mobile.twitter.com"}:
        host = "x.com"
    if host == "x.com" and (m := re.search(r"/status/(\d+)", p.path)):
        return f"https://x.com/i/status/{m[1]}"
    if host in {"youtu.be", "www.youtube.com", "youtube.com", "m.youtube.com"}:
        video = dict(parse_qsl(p.query)).get("v")
        if host == "youtu.be":
            video = p.path.strip("/")
        if video:
            return f"https://www.youtube.com/watch?v={video}"
    query = [(k, v) for k, v in parse_qsl(p.query) if not k.startswith("utm_") and k not in {"fbclid", "ref"}]
    netloc = host + (f":{p.port}" if p.port else "")
    return urlunparse((p.scheme.lower(), netloc, p.path or "/", "", urlencode(sorted(query)), ""))


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Character(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str
    aliases: list[str] = Field(default_factory=list)
    output_language: str = "zh-CN"


class Source(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    channel: str
    adapter: str
    enabled: bool = True
    seeds: list[str] = Field(default_factory=list)
    account: str | None = None
    api_url: str | None = None
    queries: list[str] = Field(default_factory=list)
    allowed_domains: list[str] = Field(default_factory=list)
    include_patterns: list[str] = Field(default_factory=list)
    exclude_patterns: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["ja", "zh", "en"])
    since: str | None = None
    until: str | None = None
    max_items: int = Field(default=50, ge=1, le=10000)
    max_depth: int = Field(default=1, ge=0, le=5)
    usages: list[Literal["facts", "style"]] = Field(default_factory=lambda: ["facts"])
    attribution: Literal["first_person", "staff", "third_party", "mixed", "unknown", "fiction"] = "unknown"
    license: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class Generation(StrictModel):
    provider: str = "codex_cli"
    model: str = "gpt-6.1-sol"
    reasoning_effort: str = "xhigh"
    service_tier: Literal["fast"] | None = None
    evidence_reasoning_effort: str | None = None
    command: str | None = None
    target_samples: int = Field(default=1000, ge=1)
    batch_size: int = Field(default=10, ge=1, le=20)
    parallel_batches: int = Field(default=1, ge=1, le=4)
    seed: int = 42
    max_tokens: int = 2048
    max_attempt_factor: int = 3
    timeout_seconds: int = 900
    capacity_retries: int = Field(default=0, ge=0, le=3)
    capacity_retry_delay_seconds: float = Field(default=15, ge=0, le=30)
    worker_profile: Literal["structured_v1"] | None = None
    tokenizer_path: str | None = None
    validation_python: str | None = None
    training_template: str | None = None
    discovery_search: bool = True
    discovery_queries_per_source: int = 4

    @model_serializer(mode="wrap")
    def preserve_legacy_service_tier(self, handler):
        data = handler(self)
        if self.service_tier is None:
            data.pop("service_tier", None)
        if self.worker_profile is None:
            data.pop("worker_profile", None)
        return data


class Config(StrictModel):
    character: Character
    sources: list[Source]
    generation: Generation = Field(default_factory=Generation)
    workspace: str = "../workspace"
    request_delay: float = Field(default=1.0, ge=0)
    max_text_documents: int = 300
    max_videos: int = 50
    config_path: str = Field(default="", exclude=True)

    @model_validator(mode="after")
    def unique_sources(self):
        if len({s.id for s in self.sources}) != len(self.sources):
            raise ValueError("Source IDs must be unique")
        for source in self.sources:
            for pattern in source.include_patterns + source.exclude_patterns:
                re.compile(pattern)
        return self

    def selected(self, channels: list[str] | None = None) -> list[Source]:
        enabled = [s for s in self.sources if s.enabled]
        if channels:
            unknown = set(channels) - {s.channel for s in enabled}
            if unknown:
                raise ValueError(f"Channels are not enabled: {sorted(unknown)}")
            enabled = [s for s in enabled if s.channel in channels]
        return enabled


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    cfg = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    cfg.config_path = str(path)
    cfg.workspace = str((path.parent / cfg.workspace).resolve())
    if cfg.generation.command and ("/" in cfg.generation.command or "\\" in cfg.generation.command):
        cfg.generation.command = os.path.abspath(path.parent / cfg.generation.command)
    for attr in ("tokenizer_path", "validation_python"):
        value = getattr(cfg.generation, attr)
        if value:
            # Resolving a virtualenv Python symlink would silently select system Python.
            setattr(cfg.generation, attr, os.path.abspath(path.parent / value))
    for source in cfg.sources:
        if source.channel == "local":
            source.seeds = [str((path.parent / s).resolve()) for s in source.seeds]
    return cfg


class Reference(StrictModel):
    url: str
    native_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiscoveryPage(StrictModel):
    items: list[Reference]
    cursor: dict[str, Any] | None = None


class RawDocument(StrictModel):
    reference: Reference
    data: bytes
    mime: str
    fetched_at: str = Field(default_factory=now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Segment(StrictModel):
    text: str
    speaker: str | None = None
    attribution: str = "unknown"
    start: float | None = None
    duration: float | None = None
    locator: str | None = None
    context: str | None = None
    preceding_question: str | None = None


class Document(StrictModel):
    identity: str
    url: str
    title: str = ""
    text: str
    language: str = "unknown"
    author: str | None = None
    published_at: str | None = None
    license: str | None = None
    revision: str | None = None
    group_key: str | None = None
    segments: list[Segment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AdapterError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        self.code, self.retryable = code, retryable
        super().__init__(message)


class Message(StrictModel):
    role: Literal["user", "assistant"]
    content: str


class Candidate(StrictModel):
    category: Literal["daily", "facts", "uncertainty"]
    scenario: str
    evidence_ids: list[str]
    messages: list[Message]


class CandidateBatch(StrictModel):
    samples: list[Candidate]


class Judgment(StrictModel):
    index: int
    accepted: bool
    grounding: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    style: int = Field(ge=1, le=5)
    reason: str


class ReviewBatch(StrictModel):
    reviews: list[Judgment]
