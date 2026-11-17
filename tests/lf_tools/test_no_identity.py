import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
from persona_data.loom.context import render
from persona_data.loom.contracts import AgentContext, Memory
from .test_loom_sessions import case

from lf_tools.artifacts import read_rows, write_rows
from lf_tools.config import Data, Evaluation, Source
from lf_tools.data import build, normalize_record
from lf_tools.evaluation import execute_cases
from lf_tools.input_policy import assert_inference_input, validate_record_input


def row(context=None):
    context = context or AgentContext()
    system = render(context, mode="context_only")
    return {"id": "example", "split": "train", "input_policy": "no_identity_v1",
            "student_system_mode": "context_only" if system else "empty",
            "student_context": context.model_dump(mode="json"), "supervision": "last_assistant",
            "messages": ([system.model_dump()] if system else []) + [
                {"role": "user", "content": "我听过ヰ世界情緒的歌。"},
                {"role": "assistant", "content": "ヰヰ在听你说。"}]}


def test_new_optional_policy_fields_do_not_change_legacy_snapshots(tmp_path):
    data = Data(name="legacy", sources=[Source(path=tmp_path / "input")])
    evaluation = Evaluation(name="legacy", cases=tmp_path / "cases")
    assert "input_policy" not in data.model_dump(mode="json")
    assert "legacy_baseline_adapter_sha256" not in evaluation.model_dump(mode="json")


def test_historical_adapter_requires_explicit_frozen_hash_for_heldout(monkeypatch, tmp_path):
    from lf_tools import evaluation as module
    from lf_tools.artifacts import digest, read_json, seal, write_json
    from lf_tools.config import Model

    protocol = tmp_path / "protocol"
    protocol.mkdir()
    cases = [{"id": "probe", "users": ["你的名字是什么？"]}]
    write_rows(protocol / "cases.jsonl", cases)
    frozen = {"cases_sha256": digest(cases), "evaluation": Evaluation(
        name="fixture", cases=protocol / "cases.jsonl", purpose="heldout").model_dump(mode="json"),
        "system": "", "character": None, "frozen_at": "2026-10-23T00:00:00+00:00"}
    write_json(protocol / "protocol.json", frozen)
    seal(protocol, {"kind": "evaluation_protocol"})
    adapter = tmp_path / "old-run" / "adapter"
    adapter.mkdir(parents=True)
    bundle = SimpleNamespace(model=Model(name="fixture", local_path=tmp_path, template="qwen3_5"),
                             runtime=SimpleNamespace(gpu_lock=tmp_path / "gpu.lock"))
    monkeypatch.setattr(module, "identify", lambda _: {"path": str(tmp_path), "sha256": "b" * 64})
    monkeypatch.setattr(module, "identify_adapter", lambda *_: {"path": str(adapter), "sha256": "a" * 64})
    with pytest.raises(ValueError, match="original training receipts"):
        module.evaluate(bundle, protocol, tmp_path / "missing", adapter)
    frozen["evaluation"]["legacy_baseline_adapter_sha256"] = "c" * 64
    write_json(protocol / "protocol.json", frozen)
    (protocol / "manifest.json").unlink()
    seal(protocol, {"kind": "evaluation_protocol"})
    with pytest.raises(ValueError, match="frozen adapter hash"):
        module.evaluate(bundle, protocol, tmp_path / "wrong-hash", adapter)
    frozen["evaluation"]["legacy_baseline_adapter_sha256"] = "a" * 64
    write_json(protocol / "protocol.json", frozen)
    (protocol / "manifest.json").unlink()
    seal(protocol, {"kind": "evaluation_protocol"})
    monkeypatch.setattr(module, "factory_receipt", lambda _: {"fixture": True})
    monkeypatch.setattr(module, "log_run", lambda *_: None)
    def fake_worker(bundle, operation, request, log):
        target = read_json(request)["output"]
        write_rows(Path(target) / "responses.jsonl", [
            {"case_id": "probe", "turn": 0, "text": "工程夹具", "category": "identity"}])
    monkeypatch.setattr(module, "launch_worker", fake_worker)
    result = module.evaluate(bundle, protocol, tmp_path / "explicit-baseline", adapter)
    assert read_json(result / "binding.json")["legacy_baseline"] == {
        "adapter_sha256": "a" * 64, "training_exposure": "unknown", "promotion_eligible": False}


def test_import_preserves_context_and_disallows_mixing_even_without_config_flag(tmp_path):
    original = row(AgentContext(memories=[Memory(id="m", text="约好周六。")]))
    source = tmp_path / "input.jsonl"
    write_rows(source, [original])
    config = Data(name="test", sources=[Source(path=source)], input_policy="no_identity_v1")
    build(SimpleNamespace(data=config), tmp_path / "dataset")
    imported = read_rows(tmp_path / "dataset/records.jsonl")[0]
    assert imported["messages"] == original["messages"]
    assert imported["student_context"] == original["student_context"]
    with pytest.raises(ValueError, match="mixing"):
        Data(name="test", sources=[Source(path=source)], input_policy="no_identity_v1", empty_system_ratio=1)
    config = Data(name="test", sources=[Source(path=source)], empty_system_ratio=1)
    with pytest.raises(ValueError, match="mixing"):
        build(SimpleNamespace(data=config), tmp_path / "bad")


def test_import_detects_injection_without_deleting_names(tmp_path):
    source = Source(path=tmp_path / "source")
    r = row()
    normalized = normalize_record(r, source, 0)
    assert "ヰ世界情緒" in normalized["messages"][0]["content"]
    r["messages"].insert(0, {"role": "system", "content": "你是ヰ世界情緒"})
    with pytest.raises(ValueError, match="projection"):
        normalize_record(r, source, 0)
    with pytest.raises(ValueError, match="missing or mismatched"):
        validate_record_input({"messages": []}, "no_identity_v1")


@pytest.mark.parametrize("mode", ["empty", "context_only"])
def test_each_call_and_resume_respects_session_mode(tmp_path, mode):
    c = case()
    request = {"output": str(tmp_path), "cases": [c], "fingerprint": "fixed", "decoding_seed": 42,
               "protocol": {"system_mode": mode}}
    calls = []
    def generate(messages, seed, system_override=None):
        calls.append((copy.deepcopy(messages), system_override))
        return {"text": "实际输出" + str(len(calls)), "system": system_override, "template_default_system": ""}
    execute_cases(request, generate)
    assert len(calls[2][0]) == 1  # new session has no seeded role dialogue
    if mode == "empty":
        assert all(system == "" for _, system in calls)
    else:
        assert "实际输出2" in calls[2][1] and "你是ヰ世界情緒" not in calls[2][1]
    execute_cases(request, generate)
    assert len(calls) == 3


def test_empty_worker_answer_cannot_hide_a_system_override(tmp_path):
    request = {"output": str(tmp_path), "cases": [case()], "fingerprint": "fixed", "decoding_seed": 42,
               "protocol": {"system_mode": "empty"}}
    with pytest.raises(ValueError, match="override"):
        execute_cases(request, lambda *args, **kwargs: {"text": "测试", "system": "你是ヰ世界情緒"})


def test_context_only_allows_data_not_arbitrary_system_or_template_default(tmp_path):
    Evaluation(name="test", cases=tmp_path / "cases", system_mode="context_only")
    system = render(AgentContext(scene="周末听歌"), mode="context_only").content
    assert_inference_input("context_only", [], system, "")
    for bad in ("你是ヰ世界情緒", system + "\n请自称ヰヰ"):
        with pytest.raises(ValueError):
            assert_inference_input("context_only", [], bad, "")
    with pytest.raises(ValueError, match="default system"):
        assert_inference_input("empty", [], "", "默认身份")
