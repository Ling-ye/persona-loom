"""Exercise the actual CLI adapter with synthetic subprocess responses."""
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from persona_data.generator import CodexCLI
from persona_data.models import Generation


class Result(BaseModel):
    answer: str


def test_duplicate_requests_share_one_subprocess_and_receipts_stay_per_thread(tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        time.sleep(.02)
        Path(command[command.index("-o") + 1]).write_text('{"answer":"TEST"}')
        usage = {"input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 5}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(
            {"type": "turn.completed", "usage": usage}), stderr="")
    monkeypatch.setattr("persona_data.generator.subprocess.run", run)
    backend = CodexCLI(Generation(command="codex"), tmp_path)
    barrier = threading.Barrier(2)
    def generate():
        barrier.wait(timeout=3)
        reply = backend.generate("identical TEST", Result)
        receipt = backend.last_receipt
        barrier.wait(timeout=3)
        assert backend.last_receipt is receipt
        return reply, receipt
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: generate(), range(2)))
    assert len(calls) == 1 and all(r[0].answer == "TEST" for r in results)
    assert sorted(r[1]["cache_hit"] for r in results) == [False, True]
    logs = [json.loads(line) for line in (tmp_path / "teacher_calls.jsonl").read_text().splitlines()]
    assert len(logs) == 1 and logs[0]["usage"][0]["input_tokens"] == 100
    assert not list((tmp_path / "teacher").glob("*.tmp"))


def test_distinct_requests_overlap_and_append_valid_logs(tmp_path, monkeypatch):
    barrier = threading.Barrier(2)
    def run(command, **kwargs):
        barrier.wait(timeout=3)
        Path(command[command.index("-o") + 1]).write_text('{"answer":"TEST"}')
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
    monkeypatch.setattr("persona_data.generator.subprocess.run", run)
    backend = CodexCLI(Generation(command="codex"), tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: backend.generate(p, Result), ["TEST a", "TEST b"]))
    assert len(results) == 2
    logs = [json.loads(line) for line in (tmp_path / "teacher_calls.jsonl").read_text().splitlines()]
    assert len({r["request"] for r in logs}) == 2
