"""Transport retries preserve completed slots and the original requested budget."""
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from persona_data.loom import cli, planning_runner
from persona_data.loom.cli import recipe_at
from persona_data.loom.pilot import quota_slots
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


def test_cumulative_cli_target_is_safe_to_repeat_after_progress(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml'
    recipe = recipe_at(path)
    ids = [s['id'] for s in quota_slots(recipe)]
    root = tmp_path / 'store'
    with Store(root) as store:
        for key in ids[:8]:
            store.put('plan', key, {'id': key})
    calls = []
    monkeypatch.setattr(cli, 'teacher_at', lambda *a: SimpleNamespace(identity={'model': 'TEST'}))
    def run(store, teacher, config, batch, limit, persona_id):
        calls.append(limit)
        for key in ids[8:8 + limit]:
            store.put('plan', key, {'id': key})
        return {'planned': 12, 'complete': False}
    monkeypatch.setattr(planning_runner, 'run_planning', run)
    args = ['plan', str(root), str(path), str(tmp_path / 'unused.yaml'), '--target-total', '12']
    runner = CliRunner()
    first = runner.invoke(cli.app, args)
    second = runner.invoke(cli.app, args)
    assert first.exit_code == second.exit_code == 0
    assert calls == [4] and '"target_reached": true' in second.stdout
    assert '"complete": false' in second.stdout


def test_cumulative_target_fills_a_prefix_hole_despite_later_plans(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml'
    ids = [s['id'] for s in quota_slots(recipe_at(path))]
    root, hole = tmp_path / 'store', ids[3]
    with Store(root) as store:
        for key in ids[:24]:
            if key != hole:
                store.put('plan', key, {'id': key})
    calls = []
    monkeypatch.setattr(cli, 'teacher_at', lambda *a: SimpleNamespace(identity={'model': 'TEST'}))
    def run(store, teacher, config, batch, limit, persona_id):
        calls.append(limit)
        store.put('plan', hole, {'id': hole})
        return {'planned': 24, 'complete': False}
    monkeypatch.setattr(planning_runner, 'run_planning', run)
    args = ['plan', str(root), str(path), 'unused.yaml', '--target-total', '12']
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0 and calls == [1]
    assert '"target_planned": 12' in result.stdout and '"target_reached": true' in result.stdout


def test_incomplete_requested_prefix_returns_failure(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml'
    ids = [s['id'] for s in quota_slots(recipe_at(path))]
    with Store(tmp_path) as store:
        for key in ids[:24]:
            if key != ids[3]:
                store.put('plan', key, {'id': key})
    monkeypatch.setattr(cli, 'teacher_at', lambda *a: SimpleNamespace(identity={'model': 'TEST'}))
    monkeypatch.setattr(planning_runner, 'run_planning', lambda *a, **k: {
        'planned': 23, 'complete': False, 'gaps': [{'slot_id': ids[3]}]})
    result = CliRunner().invoke(cli.app, ['plan', str(tmp_path), str(path), 'unused.yaml', '--target-total', '12'])
    assert result.exit_code == 1
    assert '"target_reached": false' in result.stdout


def test_cumulative_target_cannot_be_mixed_with_new_slot_limit(tmp_path):
    path = Path(__file__).parents[1] / 'configs/loom-pilot-v2-r7.yaml'
    result = CliRunner().invoke(cli.app, ['plan', str(tmp_path), str(path), 'unused.yaml',
                                          '--target-total', '12', '--limit', '4'])
    assert result.exit_code == 2
