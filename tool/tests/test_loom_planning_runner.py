"""Transport retries preserve completed slots and the original requested budget."""
from pathlib import Path
from types import SimpleNamespace

from persona_data.loom import planning_runner
from persona_data.loom.cli import recipe_at
from persona_data.loom.store import Store
from persona_data.models import AdapterError


def test_partial_planning_retry_only_processes_remaining_slots(tmp_path, monkeypatch):
    recipe = recipe_at(Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml')
    calls, delays = [], []
    teacher = SimpleNamespace(identity={'model': 'TEST fixed teacher'})
    def run(store, same_teacher, same_recipe, batch, limit, persona):
        assert same_teacher is teacher and same_recipe is recipe
        calls.append(limit)
        store.put('plan', recipe.id + f':train:{len(calls)}', {'id': recipe.id + f':train:{len(calls)}'})
        if len(calls) == 1:
            raise AdapterError('teacher_unavailable', 'TEST capacity')
        return {'planned': 2, 'complete': False}
    monkeypatch.setattr(planning_runner, 'plan_step', run)
    with Store(tmp_path) as store:
        result = planning_runner.run_planning(store, teacher, recipe, 3, 2, 'TEST', sleep=delays.append)
        assert calls == [2, 1] and delays == [15]
        assert result['planned'] == 2 and len(store.objects('planning_technical_failure')) == 1
        assert not store.objects('attempt_outcome')


def test_persistent_capacity_failure_stops_without_semantic_attempts(tmp_path, monkeypatch):
    recipe = recipe_at(Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml')
    teacher = SimpleNamespace(identity={'model': 'TEST fixed teacher'})
    delays = []
    def fail(*args):
        raise AdapterError('teacher_unavailable', 'TEST capacity')
    monkeypatch.setattr(planning_runner, 'plan_step', fail)
    with Store(tmp_path) as store:
        result = planning_runner.run_planning(store, teacher, recipe, 3, 12, 'TEST', sleep=delays.append)
        assert result['technical_circuit_open'] and not result['complete']
        assert len(store.objects('planning_technical_failure')) == 4 and delays == [15, 30, 60]
        assert not store.objects('attempt_outcome') and not store.objects('plan')
