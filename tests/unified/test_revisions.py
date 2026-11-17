import json

import pytest

from lf_tools import artifacts, native
from persona_data.loom.store import Store, write_json, write_rows
from persona_loom.contracts import RunSpec, StageResult
from persona_loom.review_summary import review_summary
from persona_loom.service import Workbench


def finish(work, run, stage, files, *, approve=True):
    lease = work.store.claim(run)
    work.store.finish(run, lease, StageResult(stage=stage, summary={}, artifacts=files))
    if approve:
        work.store.approve(run, work.store.get(run)["results"][stage]["fingerprint"])


@pytest.fixture
def completed_run(tmp_path):
    work = Workbench(tmp_path)
    spec = RunSpec(character="角色", model="base", teacher_model="teacher", search_model="search",
                   train_count=2, validation_count=1, pilot_count=1)
    run = work.create(spec.model_dump())
    root = work.store.directory(run)
    write_json(root / "identity.json", {"selected": 0})
    finish(work, run, "identify", {"identity": "identity.json"})
    with Store(root / "corpus") as corpus:
        corpus.put("evidence", "fact", {"id": "fact"})
    write_json(root / "research.json", {"ready": True})
    write_json(root / "corpus-inputs.json", {"evidence": [{"id": "fact"}]})
    finish(work, run, "research", {"sources": "research.json", "corpus_inputs": "corpus-inputs.json"})
    dialogues = []
    with Store(root / "corpus") as corpus:
        for split, index in [("train", 0), ("train", 1), ("validation", 0)]:
            plan = {"id": f"unified:{split}:{index:05d}", "split": split, "run_fingerprint": "f" * 64}
            record = {"plan": plan, "messages": [], "reviews": []}
            dialogues.append(record)
            corpus.put("plan", plan["id"], plan)
            corpus.put("accepted", plan["id"], record)
            corpus.put("attempt_outcome", plan["id"], {"plan_id": plan["id"], "status": "rejected",
                "run_fingerprint": plan["run_fingerprint"], "reasons": ["turn:0:事实无证据", "turn:1:事实无证据"]})
    write_rows(root / "pilot.jsonl", dialogues[:1])
    finish(work, run, "pilot", {"dialogues": "pilot.jsonl"})
    write_rows(root / "dialogues.jsonl", dialogues)
    finish(work, run, "dataset", {"dialogues": "dialogues.jsonl"})
    prepared, checked = root / "prepared", root / "preflight"
    write_json(prepared / "request.json", {"config": {"output_dir": str(root / "training/adapter")}})
    write_json(prepared / "binding.json", {"base": "test"})
    (prepared / "train.yaml").write_text("stage: sft\n")
    manifest = artifacts.seal(prepared, {"kind": "native_preparation"})
    write_json(checked / "preflight-result.json", {"within_memory_budget": True})
    artifacts.seal(checked, {"preparation_sha256": artifacts.digest(manifest)})
    write_json(root / "preparation.json", {"prepared": str(prepared), "checked": str(checked)})
    finish(work, run, "prepare", {"preparation": "preparation.json", "prepared": "prepared/manifest.json",
                                  "preflight": "preflight/manifest.json"})
    selected = root / "training" / "adapter"
    write_json(selected / "checkpoint.json", {})
    artifacts.seal(root / "training", {"kind": "training"})
    write_json(root / "selected-model.json", {"adapter": str(selected)})
    finish(work, run, "train", {"model": "selected-model.json", "training": "training/manifest.json"})
    write_json(root / "evaluation-report.json", {"execution_completed": True})
    finish(work, run, "evaluate", {"evaluation": "evaluation-report.json"}, approve=False)
    return work, run


@pytest.mark.parametrize(("updates", "start", "accepted"), [
    ({"excluded_sources": ["https://example.test/source"]}, "research", 0),
    ({"seed": 123}, "pilot", 0),
    ({"validation_count": 2}, "dataset", 1),
    ({"epochs": 3}, "prepare", 3),
])
def test_revision_reuses_only_compatible_completed_stages(completed_run, updates, start, accepted):
    work, parent = completed_run
    original = work.store.get(parent)
    child = work.revise(parent, updates)
    revised = work.store.verify(child)
    assert revised["stage_name"] == start and revised["status"] == "pending"
    assert set(revised["results"]) == set(revised["approvals"]) == set(revised["reused_stages"])
    for stage, approval in revised["approvals"].items():
        assert approval["run_id"] == child and approval["fingerprint"] != original["approvals"][stage]["fingerprint"]
    summary = review_summary(work.store.directory(child))
    assert summary["accepted"] == accepted
    assert summary["rejected"] == accepted
    assert sum(row[-1] for row in summary["reasons"]) == accepted
    assert work.store.get(parent) == original


def test_budget_revision_keeps_pending_evaluation_and_inherits_the_adapter(completed_run):
    work, parent = completed_run
    child = work.revise(parent, {"token_limit": 100_000})
    row = work.store.verify(child)
    assert (row["stage_name"], row["status"]) == ("evaluate", "awaiting_approval")
    assert "evaluate" not in row["approvals"]
    assert work.store.artifact_directory(row, "train") == work.store.directory(parent)
    assert not (work.store.directory(child) / "training").exists()
    work.accept_quality(child, True)
    assert not (work.store.directory(parent) / "user-acceptance.json").exists()


def test_budget_revision_after_preflight_uses_a_new_training_output(completed_run):
    work, parent = completed_run
    with work.store.db() as db:
        # Represent a parent whose preflight completed and whose training stage has not started.
        db.execute("DELETE FROM results WHERE run_id=? AND stage IN ('train','evaluate')", (parent,))
        db.execute("DELETE FROM approvals WHERE run_id=? AND stage='train'", (parent,))
        db.execute("UPDATE runs SET stage=5, status='pending' WHERE id=?", (parent,))
    child = work.revise(parent, {"request_limit": 200})
    row = work.store.verify(child)
    assert row["stage_name"] == "train"
    root = work.store.directory(child)
    prepared_root = work.store.artifact_directory(row, "prepare")
    native.start_receipt(prepared_root / "prepared", prepared_root / "preflight", output=root / "training")
    request = json.loads((root / "training/request.json").read_text())
    command = json.loads((root / "training/native-receipt.json").read_text())["official_command"]
    assert request["config"]["output_dir"] == str(root / "training/adapter")
    assert command[-1] == f"output_dir={root / 'training/adapter'}"
    assert json.loads((prepared_root / "prepared/request.json").read_text())["config"]["output_dir"] == str(
        prepared_root / "training/adapter")


def test_tampered_earlier_artifact_requires_regenerating_its_stage(completed_run):
    work, parent = completed_run
    write_json(work.store.directory(parent) / "research.json", {"ready": False})
    child = work.revise(parent, {"epochs": 3})
    row = work.store.verify(child)
    assert row["stage_name"] == "research"
    assert set(row["results"]) == {"identify"}
