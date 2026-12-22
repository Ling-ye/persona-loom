from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from persona_data.models import digest
from persona_loom.dataset_versions import public_version
from persona_loom.datasets import put_dataset, validate_recording
from persona_loom.role_workspace import DatasetJob, TrainingJob
from persona_loom.service import Workbench


def register(work, role, ident):
    data = {
        "id": ident,
        "role": role,
        "counts": {"train": 301, "validation": 2},
        "name": ident,
        "created": "2026-01-01",
        "parent": "",
        "paths": {},
    }
    with work.store.db() as db:
        put_dataset(db, data)
    return data


def test_pin_survives_restart_and_drafts_without_changing_history(tmp_path):
    w = Workbench(tmp_path)
    rid = w.catalog.resolve_role("示例", create=True)["id"]
    other = w.catalog.resolve_role("另一个角色", create=True)["id"]
    original = register(w, rid, "old")
    register(w, other, "other")
    register(w, rid, "current")
    with pytest.raises(ValueError):
        w.catalog.set_official_dataset(rid, "other")
    w.catalog.set_official_dataset(rid, "current")
    register(w, rid, "draft")
    cat = Workbench(tmp_path).catalog
    cat.set_official_dataset(rid, "current")
    assert cat.view(rid)["dataset"] == cat.official_dataset(rid) == "current"
    assert [x["id"] for x in cat.datasets(rid)] == ["current", "draft"]
    assert public_version(cat.datasets(rid)[0])["dataset_status"] == "official"
    assert cat.dataset(rid, "old") == original
    items = cat.datasets(rid, include_archived=True)
    assert [x["id"] for x in items if x.get("dataset_status") == "archived"] == ["old"]
    assert cat.training_dataset(other, "other") == "other"
    assert cat.training_dataset(other, "") == ""
    for ident in ("draft", "old"):
        with pytest.raises(ValueError, match="正式"):
            cat.training_dataset(rid, ident)


def test_only_official_is_used_for_training(tmp_path, monkeypatch):
    w = Workbench(tmp_path)
    role = w.catalog.resolve_role("示例", create=True)
    rid = role["id"]
    register(w, rid, "old")
    register(w, rid, "current")
    w.catalog.set_official_dataset(rid, "current")
    save = Mock(return_value="inert")
    monkeypatch.setattr(w.store, "create", save)
    for kind in ("pipeline", "training"):
        w.create({"character": role["name"], "kind": kind})
        spec = save.call_args.args[0]
        assert (spec.dataset_id, spec.train_count, spec.validation_count) == ("current", 301, 2)
        assert spec.epochs == 1
    with pytest.raises(ValueError, match="正式"):
        w.workspace.create(rid, TrainingJob(dataset_id="old"))
    stale = dict(spec.model_dump(), dataset_id="old")
    monkeypatch.setattr(w.store, "get", lambda _: {"stage_name": "prepare", "spec": stale})
    with pytest.raises(ValueError, match="正式"):
        w.start("stale")
    assert save.call_count == 2


def test_web_defaults_and_extension_parent(tmp_path, monkeypatch):
    work = Workbench(tmp_path)
    role = work.catalog.resolve_role("示例", create=True)["id"]
    register(work, role, "official")
    work.catalog.set_official_dataset(role, "official")
    register(work, role, "newer-draft")
    submit = Mock(return_value=("inert", False))
    service = work.workspace
    monkeypatch.setattr(work, "create_submission", submit)
    monkeypatch.setattr(service, "run", lambda *args: None)
    monkeypatch.setattr(service, "models", lambda _: {"base": "m", "bases": [{"id": "m", "path": "model"}]})
    monkeypatch.setattr(service.sources, "inputs", lambda *args: [{"kind": "file", "value": "input.txt"}])
    service.create(role, TrainingJob())
    spec = submit.call_args.args[0]
    assert spec["dataset_id"] == "official" and spec["epochs"] == 1
    for parent in (None, ""):
        service.create(role, DatasetJob(source_ids=["test"], parent_dataset_id=parent))
        assert submit.call_args.args[0]["parent_dataset_id"] == "official"


def test_recorded_turns_must_match_the_sealed_target_and_evidence():
    messages = [
        {"role": role, "content": text}
        for role, text in [("user", "甲"), ("assistant", "乙"), ("user", "丙"), ("assistant", "丁")]
    ]
    target = {"id": "two", "messages": messages, "supervision": "last_assistant"}
    row = SimpleNamespace(
        id="two",
        messages=[Mock(model_dump=lambda m=m: m, content=m["content"]) for m in messages],
        plan=SimpleNamespace(turns=2, behavior_sha256="seal", evidence_ids=["a", "b"]),
        supervised_assistant_indices=[1],
    )
    receipt = {"reason": "复核通过", "source_version": "seal", "target_sha256": digest(target)}
    evidence = {
        k: {
            "source_type": "recording",
            "version_id": "review",
            "source_sha256": "audio",
            "preceding_question": messages[i]["content"],
            "quote": messages[i + 1]["content"],
        }
        for k, i in [("a", 0), ("b", 2)]
    }
    validate_recording(row, receipt, evidence)
    with pytest.raises(ValueError, match="监督目标"):
        validate_recording(row, dict(receipt, target_sha256="other"), evidence)
    with pytest.raises(ValueError, match="逐轮证据"):
        validate_recording(row, receipt, dict(evidence, a=dict(evidence["a"], quote="改写")))
    row.supervised_assistant_indices = [0, 1]
    with pytest.raises(ValueError, match="监督目标"):
        validate_recording(row, receipt, evidence)
