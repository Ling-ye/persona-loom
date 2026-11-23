import json

import pytest
from pydantic import BaseModel

from persona_data.models import AdapterError
from persona_loom.codex_backend import CodexBackend
from persona_loom.contracts import RunSpec


class CompleteTurnVerdicts(BaseModel):
    passed: bool


class Reply(BaseModel):
    content: str


class Transport:
    def __init__(self, config, workspace):
        self.config = config
        self.windows_bridge = True
        self.last_receipt = None
        self.calls = []
        self.outputs = 8
        self.fail = False

    def generate(self, prompt, schema):
        self.calls.append(schema.__name__)
        self.last_receipt = {
            "usage": [{"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": self.outputs}],
            "terminal": True,
            "cache_hit": False,
        }
        if self.fail:
            raise AdapterError("teacher_timeout", "fixture interrupted")
        return schema(passed=True) if schema == CompleteTurnVerdicts else schema(content="example")


def test_generation_and_review_have_distinct_receipts_and_resume_a_failed_review(tmp_path, monkeypatch):
    monkeypatch.setattr("persona_loom.codex_backend.CodexCLI", Transport)
    spec = RunSpec(character="A", model="local", request_limit=3)
    backend = CodexBackend(tmp_path, spec, "pilot")
    assert backend.generate("frozen evidence", Reply).content == "example"
    write_receipt = backend.last_receipt
    assert write_receipt["skill"] == "dialogue"
    backend.cli.fail = True
    with pytest.raises(AdapterError):
        backend.generate("audit the source", CompleteTurnVerdicts)
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1
    backend.cli.fail = False
    assert backend.generate("audit the source", CompleteTurnVerdicts).passed
    assert backend.last_receipt["skill"] == "review"
    assert backend.last_receipt["skill_sha256"] != write_receipt["skill_sha256"]
    assert backend.generate("audit the source", CompleteTurnVerdicts).passed
    assert backend.last_receipt["cache_hit"]
    assert backend.usage()["requests"] == 3
    with backend._db() as db:
        rows = list(db.execute("SELECT status,receipt FROM calls ORDER BY id"))
    assert [r[0] for r in rows] == ["returned", "error", "returned"]
    assert all(json.loads(r[1])["input_sha256"] for r in rows)


def test_excess_output_stays_rejected_on_replay(tmp_path, monkeypatch):
    monkeypatch.setattr("persona_loom.codex_backend.CodexCLI", Transport)
    backend = CodexBackend(tmp_path, RunSpec(character="A", model="M", output_token_limit=512), "identify")
    backend.cli.outputs = 513
    for i in range(2):
        with pytest.raises(AdapterError):
            backend.generate("input", Reply)
    assert backend.cli.calls == ["Reply"]
    assert backend.usage() == {"requests": 1, "measured_tokens": 523, "unsettled_reserved_tokens": 0}
