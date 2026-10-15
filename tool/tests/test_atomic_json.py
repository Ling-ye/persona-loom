import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from persona_data.quality import atomic_json


def test_concurrent_snapshots_publish_whole_json_without_temp_collisions(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    barrier = Barrier(4)
    original_replace = Path.replace
    snapshots = [{"worker": i, "body": str(i) * 12000} for i in range(4)]

    def simultaneous_replace(source, destination):
        barrier.wait(timeout=10)
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", simultaneous_replace)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda value: atomic_json(target, value), snapshots))
    assert json.loads(target.read_text()) in snapshots
    assert set(tmp_path.iterdir()) == {target}


def test_failed_replace_preserves_previous_snapshot_and_cleans_own_temp(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    atomic_json(target, {"previous": True})
    original = target.read_bytes()

    def fail(source, destination):
        raise PermissionError("fixture")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(PermissionError, match="fixture"):
        atomic_json(target, {"new": True})
    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target}


def test_serialization_failure_does_not_touch_existing_snapshot(tmp_path):
    target = tmp_path / "status.json"
    atomic_json(target, {"previous": True})
    original = target.read_bytes()
    with pytest.raises(TypeError):
        atomic_json(target, {"not_json": object()})
    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target}
