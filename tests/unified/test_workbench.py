import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError
from persona_data.models import AdapterError
from persona_data.loom.store import write_json
from persona_loom.backend import OpenAIBackend
from persona_loom.contracts import RunSpec, StageResult
from persona_loom.state import RunStore, process_identity
from persona_loom.service import Workbench
from persona_loom.task_panel import render_phases


def spec(**updates):
    return RunSpec(character="原创角色", model="model", teacher_model="teacher", search_model="search", **updates)


def stage(store, run_id, name="identify"):
    lease = store.claim(run_id)
    path = store.directory(run_id) / "evidence.json"
    write_json(path, {"value":1})
    store.finish(run_id,lease,StageResult(stage=name,summary={"ok":True},artifacts={"evidence":"evidence.json"}))
    return store.get(run_id)["results"][name]["fingerprint"]


def test_offline_requires_explicit_sources():
    with pytest.raises(ValidationError):
        spec(supplement_web=False)
    assert not spec(supplement_web=False,sources=["/tmp/source.txt"]).supplement_web


@pytest.mark.parametrize(("stage", "status", "phase", "marker"), [
    ("pilot", "awaiting_approval", "准备数据集", "待确认"),
    ("prepare", "pending", "训练", "待开始"),
    ("train", "running", "训练", "进行中"),
    ("evaluate", "failed", "测评", "失败"),
])
def test_workbench_highlights_the_current_phase(stage, status, phase, marker):
    rendered = render_phases({"stage_name": stage, "status": status})
    assert rendered.count('aria-current="step"') == 1
    assert f'<li aria-current="step"><strong>{phase}</strong><span>{marker}</span>' in rendered


def test_independent_evaluation_skips_data_and_training_and_export_follows_evaluation():
    row = {"stage_name": "evaluate", "status": "running", "spec": {"evaluation_version": "version"}}
    during = render_phases(row)
    assert during.count("<span>已跳过</span>") == 2
    assert '<li aria-current="step"><strong>测评</strong><span>进行中</span>' in during
    after = render_phases({**row, "stage_name": "package", "status": "completed"})
    assert after.count("<span>已跳过</span>") == 2
    assert "<li><strong>测评</strong><span>已完成</span>" in after
    assert 'aria-current="step"' not in after


def test_secret_cannot_enter_run_spec():
    with pytest.raises(ValidationError):
        spec(api_key="secret")


def test_duplicate_start_and_approval(tmp_path):
    store = RunStore(tmp_path)
    ident = store.create(spec())
    lease = store.claim(ident)
    with pytest.raises(ValueError):
        store.claim(ident)
    store.fail(ident,lease,"network")
    fp = stage(store,ident)
    assert store.get(ident)["status"] == "awaiting_approval"
    with pytest.raises(ValueError):
        store.approve(ident,"outdated")
    store.approve(ident,fp)
    assert store.get(ident)["stage_name"] == "research"
    with pytest.raises(ValueError):
        store.approve(ident,fp)


def test_tampered_confirmed_input_blocks_next_stage(tmp_path):
    store = RunStore(tmp_path)
    ident = store.create(spec())
    fp = stage(store,ident)
    store.approve(ident,fp)
    write_json(store.directory(ident) / "evidence.json", {"value":2})
    with pytest.raises(ValueError,match="发生改变"):
        store.claim(ident)


def test_restart_and_pid_reuse(tmp_path):
    store = RunStore(tmp_path)
    ident = store.create(spec())
    lease = store.claim(ident)
    store.attach(ident,lease)
    other = RunStore(tmp_path)
    other.recover()
    assert other.get(ident)["status"] == "running"
    with store.db() as db:
        db.execute("UPDATE runs SET process_start='old-pid' WHERE id=?",(ident,))
    other.recover()
    assert other.get(ident)["status"] == "interrupted"


def test_local_credentials_survive_restart_but_do_not_enter_run_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-api-secret")
    work = Workbench(tmp_path)
    assert work.settings.effective()["openai_api_key"] == "env-api-secret"
    work.credentials("test-api-secret","test-hf-secret")
    restarted = Workbench(tmp_path)
    assert restarted.settings.effective() == {"openai_api_key":"test-api-secret", "hf_token":"test-hf-secret"}
    assert restarted.settings.path.stat().st_mode & 0o777 == 0o600
    assert "test-api-secret" not in restarted.credential_status()
    restarted.credentials("", "replacement-hf-secret")
    assert Workbench(tmp_path).settings.effective()["openai_api_key"] == "test-api-secret"
    ident = work.create(spec().model_dump())
    new = work.revise(ident,{"train_count":300})
    assert work.store.get(new)["parent_id"] == ident
    assert work.store.get(ident)["spec"]["train_count"] == 200
    for path in tmp_path.rglob("*"):
        if path.is_file() and path != work.settings.path:
            assert b"test-api-secret" not in path.read_bytes()
            assert b"test-hf-secret" not in path.read_bytes()


def test_manual_file_edit_is_used_on_the_next_stage_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-test-key")
    work = Workbench(tmp_path)
    ident = work.create(spec(teacher_backend="openai").model_dump())
    work.credentials("initial-test-key")
    work.settings.path.write_text('{"openai_api_key":"edited-test-key"}', encoding="utf-8")
    received = {}
    monkeypatch.setattr("persona_loom.service.subprocess.Popen",
                        lambda *args, **kwargs: received.update(kwargs["env"]))
    work.start(ident)
    assert received["OPENAI_API_KEY"] == "edited-test-key"


def test_missing_openai_credentials_points_to_local_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    work = Workbench(tmp_path)
    ident = work.create(spec(teacher_backend="openai").model_dump())
    with pytest.raises(ValueError, match=r"settings/api\.local\.json.*OPENAI_API_KEY"):
        work.start(ident)
    assert work.store.get(ident)["status"] == "pending"


class Answer(BaseModel):
    value: int


def response(**updates):
    value = dict(id="resp_1",model="teacher",status="completed",output=[],output_parsed=Answer(value=4),
                 usage=SimpleNamespace(total_tokens=30,model_dump=lambda:{"input_tokens":20,"output_tokens":10}),output_text="")
    return SimpleNamespace(**(value|updates))


class Client:
    def __init__(self, results):
        self.results = iter(results)
        self.requests = []
        self.responses = self

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        value = next(self.results)
        if isinstance(value,Exception):
            raise value
        return value

    create = parse


def test_api_cache_structured_and_no_tools(tmp_path):
    client = Client([response()])
    backend = OpenAIBackend(tmp_path,spec(),client=client)
    assert backend.generate("test",Answer).value == 4
    assert backend.generate("test",Answer).value == 4
    assert len(client.requests) == 1
    assert "tools" not in client.requests[0]
    assert client.requests[0]["store"] is False
    assert backend.usage()["measured_tokens"] == 30
    with pytest.raises(ValueError):
        backend.generate("test",Answer,search=True)


@pytest.mark.parametrize("value,code",[
    (response(status="incomplete"),"api_incomplete"),
    (response(output=[SimpleNamespace(content=[SimpleNamespace(type="refusal")])]),"api_refusal"),
    (response(output_parsed=None),"api_invalid_output")])
def test_bad_api_results_never_cached(tmp_path,value,code):
    backend = OpenAIBackend(tmp_path,spec(),client=Client([value]))
    with pytest.raises(AdapterError) as exc:
        backend.generate("test",Answer)
    assert exc.value.code == code
    assert not list(tmp_path.glob("cache/*.json"))


def test_budget_checked_before_network_and_restart(tmp_path):
    client = Client([response(), response()])
    backend = OpenAIBackend(tmp_path,spec(request_limit=1),client=client)
    backend.generate("first",Answer)
    restored = OpenAIBackend(tmp_path,spec(request_limit=1),client=client)
    with pytest.raises(AdapterError,match="预算"):
        restored.generate("second",Answer)
    assert len(client.requests) == 1


def test_search_returns_urls_as_discovery_only(tmp_path):
    output = [SimpleNamespace(action=SimpleNamespace(sources=[SimpleNamespace(url="https://example.com/original")]),content=[])]
    client = Client([response(output=output,output_text="Summary is not evidence")])
    backend = OpenAIBackend(tmp_path,spec(),client=client,model="search")
    found = backend.discover("search")
    assert found["discovery_only"]
    assert found["urls"] == ["https://example.com/original"]
    assert client.requests[0]["tools"] == [{"type":"web_search"}]


def test_ambiguous_identity_requires_choice(tmp_path):
    work = Workbench(tmp_path)
    ident = work.create(spec().model_dump())
    root = work.store.directory(ident)
    identity = {"candidates":[{"name":"A"},{"name":"B"}],"selected":None}
    write_json(root / "identity.json",identity)
    lease = work.store.claim(ident)
    work.store.finish(ident,lease,StageResult(stage="identify",summary=identity,artifacts={"identity":"identity.json"}))
    fp = work.store.get(ident)["results"]["identify"]["fingerprint"]
    with pytest.raises(ValueError,match="选择"):
        work.approve(ident,fp)
    work.choose_character(ident,1)
    new_fp = work.store.get(ident)["results"]["identify"]["fingerprint"]
    assert fp != new_fp
    work.approve(ident,new_fp)


def test_imports_do_not_require_gpu():
    from persona_loom.ui import build
    from persona_loom.worker import execute
    from persona_loom.training import TEMPLATES
    assert "llama" not in TEMPLATES
    assert callable(build) and callable(execute)


def test_rate_limit_retries_have_a_physical_request_cap(tmp_path,monkeypatch):
    class RateLimit(Exception):
        status_code = 429
    monkeypatch.setattr("persona_loom.backend.time.sleep",lambda _:None)
    client = Client([RateLimit(),RateLimit(),RateLimit()])
    backend = OpenAIBackend(tmp_path,spec(),client=client)
    with pytest.raises(AdapterError):
        backend.generate("bounded",Answer)
    assert len(client.requests) == backend.usage()["requests"] == 3
    assert backend.usage()["unsettled_reserved_tokens"] > 0
    assert not list(tmp_path.glob("cache/*.json"))


def test_manifest_approval_also_verifies_referenced_bytes(tmp_path):
    from lf_tools.artifacts import seal
    store = RunStore(tmp_path)
    ident = store.create(spec())
    root = store.directory(ident)
    folder = root/"bundle"
    folder.mkdir()
    (folder/"source.txt").write_text("original")
    seal(folder,{})
    lease = store.claim(ident)
    store.finish(ident,lease,StageResult(stage="identify",summary={},artifacts={"bundle":"bundle/manifest.json"}))
    fp = store.get(ident)["results"]["identify"]["fingerprint"]
    store.approve(ident,fp)
    (folder/"source.txt").write_text("altered")
    with pytest.raises(ValueError,match="Artifact changed"):
        store.claim(ident)
