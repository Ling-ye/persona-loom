"""Regression coverage for version selection, continuation and resident local chat."""

import sys
import time
from pathlib import Path

import pytest

import lf_tools.models
from lf_tools.artifacts import gpu_lock, gpu_lock_owner
from persona_loom import model_preview, service
from persona_loom.base_models import base_choices
from persona_loom.catalog import approve_version, put_version
from persona_loom.model_actions import continuation_branch, start_version_task
from persona_loom.service import Workbench
from persona_loom.version_tree import parents_by_id, render_tree, short_ids
from tests.unified.test_character_workspace import version


def test_forest_uses_scoped_recorded_parents_and_unique_short_ids(tmp_path):
    first = version(tmp_path, "12345678a101")
    child = version(tmp_path, "12345678a201", parent=first["id"])
    sibling = version(tmp_path, "567876540000", parent=first["id"])
    other = version(tmp_path, "9012345611", base="9b", parent=child["id"])
    orphan = version(tmp_path, "9012345622", parent="missing")
    missing = version(tmp_path, "991122330000", parent=child["id"])
    Path(missing["adapter"], "adapter_model.safetensors").unlink()
    rows = [first, child, sibling, other, orphan, missing]
    assert parents_by_id(rows) == {
        first["id"]: None, child["id"]: first["id"], sibling["id"]: first["id"],
        other["id"]: None, orphan["id"]: None, missing["id"]: child["id"],
    }
    labels = short_ids(rows)
    assert labels[first["id"]] == "12345678a1"
    assert labels[child["id"]] == "12345678a2"
    assert len(set(labels.values())) == len(rows)
    available = Workbench(tmp_path / "work").catalog.has_model_files
    other["base"]["files"] = {"model-00002-of-00002.safetensors": "registered"}
    assert not available(other) and available(child)
    html = render_tree(rows, child["id"], available)
    assert f'data-version="{child["id"]}" aria-pressed="true"' in html
    assert ">12345678a2</button>" in html
    assert f'<li class="pl-version-missing"><button type="button" data-version="{missing["id"]}"' in html


def test_base_picker_uses_one_choice_for_registered_paths_and_legacy_captions(tmp_path):
    four = tmp_path / "models/Qwen3.5-4B"
    nine = tmp_path / "models/Qwen3.5-9B"
    four.mkdir(parents=True)
    nine.mkdir()
    link = tmp_path / "linked-nine"
    link.symlink_to(nine, target_is_directory=True)
    versions = [
        {"base": {"sha256": "0c3129c0" + "a" * 56, "path": str(four)}},
        {"base": {"sha256": "66f0ad0a" + "b" * 56, "path": str(nine)}},
        {"base": {"sha256": "66f0ad0a" + "b" * 56, "path": str(link)}},
    ]
    four_key, nine_key = (version["base"]["sha256"] for version in versions[:2])
    expected = [("Qwen3.5-4B", four_key), ("Qwen3.5-9B", nine_key)]
    for alias in (None, nine_key, "Qwen3.5-9B", "Qwen3.5-9B · 66f0ad0a", "models/Qwen3.5-9B", str(link)):
        choices, selected, paths = base_choices(versions, "models/Qwen3.5-9B", alias, assets=tmp_path)
        assert (choices, selected, paths[nine_key]) == (expected, nine_key, str(nine))
    choices, selected, _ = base_choices(versions, str(nine), "Qwen3.5-4B · Qwen3.5-", assets=tmp_path)
    assert (choices, selected) == (expected, four_key)


def test_base_picker_offers_configured_base_without_versions(tmp_path):
    choices, selected, paths = base_choices([], "Qwen/Qwen3.5-9B", "Qwen3.5-9B", assets=tmp_path)
    assert choices == [("Qwen3.5-9B", selected)]
    assert paths[selected] == "Qwen/Qwen3.5-9B"


def test_base_picker_keeps_distinct_fingerprints_at_the_same_path(tmp_path):
    base_path = str(tmp_path / "Qwen3.5-9B")
    current = "66f0ad0a1" + "a" * 55
    older = "66f0ad0a2" + "b" * 55
    records = [{"base": {"sha256": key, "path": base_path}} for key in (current, older)]
    choices, selected, _ = base_choices(records, base_path, older, assets=tmp_path)
    assert selected == older
    assert choices == [("Qwen3.5-9B · 66f0ad0a1", current), ("Qwen3.5-9B · 66f0ad0a2", older)]
    _, default, _ = base_choices(records, base_path, "Qwen3.5-9B", assets=tmp_path)
    assert default == current


def test_continue_uses_selected_adapter_and_chooses_branch_without_moving_heads(tmp_path, monkeypatch):
    work = Workbench(tmp_path / "state")
    root = version(tmp_path, "old-version")
    head = version(tmp_path, "main-head", parent=root["id"])
    alt = version(tmp_path, "alternate-head", parent=root["id"])
    for item in (root, head, alt):
        item["base"]["template"] = "qwen3_5"
    with work.store.db() as db:
        put_version(db, root)
        approve_version(db, head, "main", None)
        approve_version(db, alt, "try", None)
    calls = []
    monkeypatch.setattr(work, "start", calls.append)
    assert continuation_branch(work.catalog, head) == "main"
    assert continuation_branch(work.catalog, alt) == "try"
    work.catalog.fork("amiya", alt["id"], "other")
    assert continuation_branch(work.catalog, alt).startswith("from-alternat-")
    run = start_version_task(
        work, "amiya", root["id"], "", sources=["refs.txt"], template="different", supplement_web=False,
    )
    row = work.store.get(run)
    assert calls == [run] and row["stage_name"] == "identify"
    assert row["spec"]["parent_version"] == root["id"]
    assert row["spec"]["model"] == root["base"]["path"]
    assert row["spec"]["template"] == "qwen3_5"
    assert row["spec"]["branch"].startswith("from-old-vers-")
    assert work.catalog.branches("amiya", "base-hash") == {
        "main": head["id"], "try": alt["id"], "other": alt["id"],
    }


@pytest.fixture
def preview_workspace(tmp_path, monkeypatch):
    factory = tmp_path / "factory"
    package = factory / "src/llamafactory"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "chat.py").write_text('''
from types import SimpleNamespace

class ChatModel:
    def __init__(self, args):
        assert (args.get("quantization_bit"), args.get("quantization_method")) == (
            (4, "bnb") if args["adapter_name_or_path"].endswith("preview-a") else (None, None)
        )
        self.engine = SimpleNamespace(template=SimpleNamespace(default_system=""))
    def chat(self, messages, *, system, max_new_tokens, do_sample, repetition_penalty=None):
        assert system == "" and max_new_tokens == 384 and not do_sample
        if messages[-1]["content"] == "repeat":
            return [SimpleNamespace(response_text="我" * 384, response_length=384, finish_reason="length")]
        if messages[-1]["content"] == "fail":
            raise RuntimeError("simulated inference failure")
        return [SimpleNamespace(response_text=f"turn-{len(messages)}", response_length=4, finish_reason="stop")]
''', encoding="utf-8")
    work = Workbench(tmp_path / "state")
    first = version(tmp_path, "preview-a", base="9b")
    second = version(tmp_path, "preview-b")
    first["method"] = "qlora"
    bases = {}
    for item in (first, second):
        item["base"]["template"] = "qwen3_5"
        bases[item["base"]["path"]] = item["base"]["sha256"]
        with work.store.db() as db:
            put_version(db, item)
    monkeypatch.setattr(model_preview, "resolve_factory", lambda spec: (factory, Path(sys.executable)))
    monkeypatch.setattr("persona_loom.training.resolve_factory", lambda spec: (factory, Path(sys.executable)))
    monkeypatch.setattr(lf_tools.models, "identify", lambda path: {"sha256": bases[path]})
    monkeypatch.setattr(model_preview, "assets_root", lambda: tmp_path)
    monkeypatch.setattr(service, "assets_root", lambda: tmp_path)
    try:
        yield work, tmp_path / "artifacts/gpu.lock"
    finally:
        work.close()


def wait_phase(preview, phase):
    end = time.monotonic() + 15
    while time.monotonic() < end:
        status = preview.status()
        if status.phase == phase:
            return status
        if status.phase == "failed":
            pytest.fail(status.message)
        time.sleep(0.02)
    pytest.fail(f"expected {phase}, got {preview.status()}")


def test_preview_reuses_process_isolates_histories_and_releases_gpu(preview_workspace):
    work, lock = preview_workspace
    preview = work.preview
    preview.start("amiya", "preview-a")
    wait_phase(preview, "ready")
    pid = gpu_lock_owner(lock)
    assert pid
    preview.start("amiya", "preview-a")
    assert preview.chat("amiya", "preview-a", "first")[-1]["content"] == "turn-1"
    with pytest.raises(ValueError, match="复读"):
        preview.chat("amiya", "preview-a", "repeat")
    assert len(work.catalog.conversation("amiya", "preview-a")) == 2
    assert preview.status().phase == "ready"
    assert preview.chat("amiya", "preview-a", "second")[-1]["content"] == "turn-3"
    assert gpu_lock_owner(lock) == pid
    assert len(list((work.store.home / "model-previews").glob("*.log"))) == 1
    with pytest.raises(ValueError, match="停止试聊"):
        work.check_gpu("train")
    with pytest.raises(ValueError, match="已变化"):
        preview.start("amiya", "preview-b")
    preview.start("amiya", "preview-b", previous=("amiya", "preview-a"))
    wait_phase(preview, "ready")
    assert gpu_lock_owner(lock) != pid
    assert preview.chat("amiya", "preview-b", "first")[-1]["content"] == "turn-1"
    assert len(work.catalog.conversation("amiya", "preview-a")) == 4
    with pytest.raises(ValueError, match="推理进程中断"):
        preview.chat("amiya", "preview-b", "fail")
    wait_phase(preview, "failed")
    assert gpu_lock_owner(lock) is None
    assert len(work.catalog.conversation("amiya", "preview-b")) == 2


def test_preview_reports_gpu_contention_and_can_stop_after_retry(preview_workspace):
    work, lock = preview_workspace
    with gpu_lock(lock):
        work.preview.start("amiya", "preview-a")
        assert "显卡" in wait_phase(work.preview, "failed").message
    work.preview.start("amiya", "preview-a")
    wait_phase(work.preview, "ready")
    work.preview.stop(expected=("amiya", "preview-a"))
    assert work.preview.status().phase == "stopped"
    with gpu_lock(lock):
        assert gpu_lock_owner(lock)


def test_one_shot_surfaces_recovery_failure_and_can_chat_again(preview_workspace, tmp_path):
    work, _ = preview_workspace
    selected = work.catalog.version("amiya", "preview-b")

    def chat(content):
        return work.chat_selected(tmp_path, selected, {}, "lora", [{"role": "user", "content": content}])

    with pytest.raises(ValueError, match="复读"):
        chat("repeat")
    assert chat("first") == "turn-1"
