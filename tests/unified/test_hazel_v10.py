"""Exercise the V9-only upgrade boundary without private dialogues or model files."""

from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from persona_data.loom.store import write_json
from persona_loom.catalog import Catalog
from persona_loom.datasets import put_dataset
from persona_loom.state import RunStore


@pytest.fixture
def upgrade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("upgrade_hazel_v10")


@pytest.fixture
def role(tmp_path):
    cat = Catalog(RunStore(tmp_path))
    rid = cat.resolve_role("示例角色", create=True)["id"]
    return cat, rid


def snapshot(rid, name, seal, parent=""):
    return {
        "role": rid,
        "id": name,
        "name": name,
        "source_release": seal,
        "parent": parent,
        "created": "2026-01-01",
        "counts": {"train": 301 if not parent else 321, "validation": 2},
        "paths": {},
    }


def test_upgrade_requires_active_v9_and_archives_it_once(role, upgrade):
    cat, rid = role
    old = snapshot(rid, "old", upgrade.v9.SEAL)
    new = snapshot(rid, "new", upgrade.SEAL, parent="old")
    with cat.store.db() as db:
        put_dataset(db, old)
    with pytest.raises(ValueError, match="已启用"):
        upgrade.upgrade_origin(cat, rid)
    cat.set_official_dataset(rid, "old")
    assert upgrade.upgrade_origin(cat, rid) == (old, None)
    cat.set_official_dataset(rid, "new", snapshot=new, expected_parent="old")
    assert upgrade.upgrade_origin(cat, rid) == (old, new)
    assert cat.training_dataset(rid, "") == "new"
    with pytest.raises(ValueError, match="正式"):
        cat.training_dataset(rid, "old")
    assert {x["id"]: x["dataset_status"] for x in cat.datasets(rid, include_archived=True)} == {
        "new": "official",
        "old": "archived",
    }


def test_changed_parent_cannot_be_overwritten_by_delayed_activation(role, upgrade):
    cat, rid = role
    for name, seal in [("old", upgrade.v9.SEAL), ("replacement", "other")]:
        cat.set_official_dataset(rid, name, snapshot=snapshot(rid, name, seal))
    with pytest.raises(ValueError, match="正式 V9"):
        upgrade.upgrade_origin(cat, rid)
    with pytest.raises(ValueError, match="升级起点"):
        cat.set_official_dataset(
            rid, "new", snapshot=snapshot(rid, "new", upgrade.SEAL, "old"), expected_parent="old"
        )
    assert cat.official_dataset(rid) == "replacement"
    assert {x["id"] for x in cat.datasets(rid, include_archived=True)} == {"old", "replacement"}


def test_inherit_restores_unchanged_rows_and_rejects_mask_or_evaluation_drift(upgrade, monkeypatch):
    row = SimpleNamespace(
        messages=["first", "second"],
        conversation_id="example",
        plan=SimpleNamespace(split="train", evidence_ids=["ref"]),
        supervised_assistant_indices=[1],
    )
    old = [SimpleNamespace(**vars(row), id=str(i)) for i in range(303)]
    receipt = {"samples": {r.id: "previous" for r in old}, "protected_cases": ["a"], "deleted_ids": ["b"]}
    refs = [{"id": "ref", "version": "one"}]
    paths = {"development": [], "heldout": [], "splits": {}}
    monkeypatch.setattr(upgrade, "checked_paths", lambda _: nullcontext(paths))
    monkeypatch.setattr(upgrade, "load_content", lambda _: (old, {"evidence": refs}, receipt))
    monkeypatch.setattr(upgrade, "read_rows", lambda rows: rows)
    monkeypatch.setattr(upgrade.v9, "read", lambda data: data)
    ledger = dict(receipt, samples={"new": "latest"})
    rows = [SimpleNamespace(**vars(r)) for r in old] + [SimpleNamespace(id="new")]
    cases = {"development": [], "heldout": []}
    args = ({}, rows, refs, {}, cases, ledger)
    upgrade.inherit(*args)
    assert rows[0] is old[0]
    assert ledger["samples"] == {**receipt["samples"], "new": "latest"}
    rows[0] = SimpleNamespace(**dict(vars(old[0]), supervised_assistant_indices=[0, 1]))
    with pytest.raises(ValueError, match="历史目标"):
        upgrade.inherit(*args)
    cases["heldout"] = ["changed"]
    with pytest.raises(ValueError, match="评测分区"):
        upgrade.inherit(*args)


def test_release_seal_is_checked_before_reading_its_paths(tmp_path, upgrade, monkeypatch):
    src = tmp_path / "hazel-curated-v10"
    src.mkdir()
    write_json(src / "seal.json", {"version": "V10", "files": {}})
    validate_parent = Mock()
    monkeypatch.setattr(upgrade.v9, "verify", validate_parent)
    with pytest.raises(ValueError, match="封存清单"):
        upgrade.verify(tmp_path)
    validate_parent.assert_not_called()


def test_inventory_uses_both_parts_once_and_retains_old_folder(tmp_path, upgrade):
    out = tmp_path / "hazel-official"
    for v in ("v9", "v10"):
        (tmp_path / ("hazel-curated-" + v)).mkdir()
    data = [{"id": "old", "dataset_status": "archived"}, {"id": "new", "dataset_status": "official"}]
    upgrade.v9.write_inventory(tmp_path, "role", "new", data, "V10", upgrade.PARTS, upgrade.SEAL)
    current = upgrade.v9.read(out / "current.json")
    assert current["dataset_id"] == current["extension_parent"] == "new"
    assert (current["dialogues"], current["targets"]) == (300, 321)
    assert [(x["path"], x["passes"]) for x in current["train"]] == [
        ("hazel-curated-v10/core-v10/train.jsonl", 1),
        ("hazel-curated-v10/scene-v10/train.jsonl", 1),
    ]
    assert upgrade.v9.read(out / "archive/sources.json") == [
        {"path": "hazel-curated-v9", "type": "historical"}
    ]
