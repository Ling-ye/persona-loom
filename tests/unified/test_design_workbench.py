import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from persona_data.loom.store import write_json
from persona_loom.cli import app
from persona_loom.contracts import RunSpec, StageResult
from persona_loom.layers import research_stage
from persona_loom.service import Workbench


def research_run(tmp_path, spec):
    work = Workbench(tmp_path / "home")
    run = work.create(spec)
    lease = work.store.claim(run)
    root = work.store.directory(run)
    write_json(root / "identity.json", {"candidates": [{"name": "星灯", "aliases": [], "world": "原创"}], "selected": 0})
    work.store.finish(run, lease, StageResult(stage="identify", summary={}, artifacts={"identity": "identity.json"}))
    work.approve(run, work.store.get(run)["results"]["identify"]["fingerprint"])
    return work, run, root


def test_missing_sources_explain_what_to_collect_before_loading_model_or_spending(tmp_path, monkeypatch):
    spec = RunSpec(character="星灯", model="unused", supplement_web=False, sources=[str(tmp_path / "missing")])
    work, run, root = research_run(tmp_path, spec)
    def unexpected(*args):
        pytest.fail("No teacher request or model load should be necessary")
    monkeypatch.setattr("persona_loom.training.resolve_model", unexpected)
    task = SimpleNamespace(root=root, stage="research", spec=spec,
                           teacher=SimpleNamespace(generate=unexpected, usage=lambda: {"requests": 0}))
    lease = work.store.claim(run)
    result = research_stage(task)
    assert result.quality_passed is False and "blueprint" in result.artifacts and "model" not in result.artifacts
    assert result.summary["failures"][0]["error"] == "missing_path"
    work.store.finish(run, lease, result)
    fp = work.store.get(run)["results"]["research"]["fingerprint"]
    with pytest.raises(ValueError, match="补充语料"):
        work.approve(run, fp)
    view = work.dataset_design(run)
    assert view["mode"] == "frozen"
    assert {g["split"] for g in view["blueprint"]["gaps"] if g["blocking"]} == {"train", "validation", "test"}
    out = CliRunner().invoke(app, ["workflow", "design", run, "--home", str(work.store.home)])
    assert out.exit_code == 0 and "说话人" in out.stdout and "阻止生成" in out.stdout
    revised = work.revise(run, {"train_count": 7})
    assert work.store.get(revised)["stage_name"] == "research"
    assert not (work.store.directory(revised) / "dataset-blueprint.json").exists()


def test_historical_corpus_design_is_a_readonly_preview(tmp_path):
    work, run, root = research_run(tmp_path, RunSpec(character="星灯", model="test"))
    write_json(root / "research.json", {"ready": False, "evidence": [], "gaps": ["empty"]})
    before = (root / "research.json").read_bytes()
    out = CliRunner().invoke(app, ["workflow", "design", run, "--home", str(work.store.home), "--json"])
    assert out.exit_code == 0 and json.loads(out.stdout)["mode"] == "preview"
    assert not (root / "dataset-blueprint.json").exists()
    assert (root / "research.json").read_bytes() == before

def test_imported_dataset_requires_matching_question_and_grading_receipt(tmp_path):
    from persona_loom.datasets import validate_question_audit
    plan = SimpleNamespace(id="slot", split="train", evidence_ids=["v"])
    row = SimpleNamespace(id="dialogue", plan=plan, messages=[
        SimpleNamespace(content="你会怎么说？"), SimpleNamespace(content="我们慢慢说。")])
    slot = {"slot": "slot", "record_id": "dialogue", "result": "accepted", "split": "train",
            "opening": row.messages[0].content, "evidence_ids": ["v"], "success_criteria": ["回应眼前的事"],
            "screenings": [{"accepted": True, "review_call": "screen"}], "review_call": "judge",
            "criterion_findings": [{"criterion_index": 0, "demonstrated": True, "quote": "慢慢说", "message_index": 1}]}
    paths = {k: tmp_path / k for k in ("blueprint", "question_audit")}
    write_json(paths["blueprint"], {"ready": True})
    audit = {"accepted": 1, "target": 1, "slots": [slot]}
    write_json(paths["question_audit"], audit)
    validate_question_audit(paths, [row])
    slot["criterion_findings"][0]["quote"] = "另一句没说过的话"
    write_json(paths["question_audit"], audit)
    with pytest.raises(ValueError, match="评分引文"):
        validate_question_audit(paths, [row])

def test_role_can_request_materials_before_creating_a_task(tmp_path):
    result = CliRunner().invoke(app, ["workflow", "design", "--role", "amiya", "--home", str(tmp_path)])
    assert result.exit_code == 0
    assert all(text in result.stdout for text in ("阿米娅", "尚未读取原文", "说话人", "独立"))
    assert Workbench(tmp_path).store.list() == []
