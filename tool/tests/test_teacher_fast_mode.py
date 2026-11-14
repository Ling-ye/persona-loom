import json
import subprocess
from pathlib import Path

from pydantic import BaseModel

from persona_data.generator import CodexCLI
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher
from persona_data.models import Generation


class Result(BaseModel):
    answer: str


def test_fast_mode_reaches_cli_and_has_separate_backend_and_teacher_cache(tmp_path, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        Path(command[command.index('-o') + 1]).write_text(json.dumps({'answer': 'fixture'}))
        return subprocess.CompletedProcess(command, 0, stdout='', stderr='')

    monkeypatch.setattr('persona_data.generator.subprocess.run', run)
    common = dict(command='codex', model='gpt-6.1-sol', reasoning_effort='high')
    ordinary = CodexCLI(Generation(**common), tmp_path / 'cache')
    fast = CodexCLI(Generation(**common, service_tier='fast'), tmp_path / 'cache')
    assert 'service_tier' not in ordinary.config.model_dump()
    with Store(tmp_path / 'store') as store:
        base_teacher, fast_teacher = Teacher(store, ordinary), Teacher(store, fast)
        _, normal_id, _ = base_teacher.call('probe', 'fixture only', {}, Result)
        _, fast_id, _ = fast_teacher.call('probe', 'fixture only', {}, Result)
        assert normal_id != fast_id
        assert fast_teacher.identity['service_tier'] == 'fast'
        assert 'service_tier' not in base_teacher.identity
        fast_teacher.call('probe', 'fixture only', {}, Result)
    assert len(calls) == 2
    assert not any('service_tier=' in arg for arg in calls[0])
    assert 'service_tier="fast"' in calls[1] and 'features.fast_mode=true' in calls[1]
    assert 'model_reasoning_effort="high"' in calls[1]
    assert fast.last_receipt['requested_service_tier'] == 'fast'
    assert fast.last_receipt['effective_service_tier'] is None
    assert len(list((fast.workspace / 'teacher').glob('*.json'))) == 2
