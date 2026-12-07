import json
import sys

import pytest
from fastapi.testclient import TestClient

from persona_data.loom.prompt_packing import MARKER
from persona_data.loom.store import file_hash, read_rows
from persona_data.models import AdapterError
from persona_loom import worker
from persona_loom.dataflow import ScenarioDraft
from persona_loom.datasets import checked_paths, checkout_version, materialize_records
from persona_loom.http_api import build_app
from persona_loom.service import Workbench
from tests.unified.test_question_quality import QuestionTeacher


class IncrementalTeacher(QuestionTeacher):
    mode = "initial"

    def generate(self, prompt, schema):
        if schema.__name__ == "SemanticOverlapReview":
            comparisons = json.loads(prompt.split(MARKER)[1])["protected"]
            return schema(
                comparisons=[
                    {"index": c["index"], "relation": "distinct_task", "reason": "任务不同"}
                    for c in comparisons
                ]
            )
        if self.mode != "initial" and schema is ScenarioDraft:
            card = json.loads(prompt.split(MARKER)[1])["card"]
            if self.mode == "budget" and card["split"] == "validation":
                raise AdapterError("budget_exhausted", "测试预算已耗尽", retryable=False)
            value = super().generate(prompt, schema)
            value.opening = "明天去海边，给我想个好记的集合暗号吧。"
            return value
        return super().generate(prompt, schema)


def test_automatic_build_resume_edit_merge_and_budget(tmp_path, monkeypatch):
    work = Workbench(tmp_path / "app")
    role = work.catalog.resolve_role("星灯", "原创", create=True)["id"]
    api = TestClient(build_app(work), base_url="http://127.0.0.1")
    path = "/api/v1/roles/" + role
    source = tmp_path / "资料"
    source.mkdir()
    for i in range(3):
        (source / f"{i}.txt").write_text(f"独立来源{i}\n星灯：山脚有第{i}盏灯。")
    entry = api.post(path + "/sources", json={"kind": "directory", "value": str(source)}).json()
    job = {
        "source_ids": [entry["id"]],
        "train_count": 1,
        "validation_count": 1,
        "pilot_count": 1,
        "eval_cases_per_split": 2,
        "search_policy": "off",
        "request_id": "first",
    }
    monkeypatch.setattr(work, "start", lambda *_: None)
    agent = IncrementalTeacher()
    monkeypatch.setattr("persona_loom.layers.teacher", lambda *_: agent)
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)

    def run(ident, recover_only=False):
        lease = work.store.claim(ident, recover_only=recover_only)
        monkeypatch.setattr(sys, "argv", ["worker", str(work.store.home), ident, lease])
        worker.main()

    first = api.post(path + "/dataset-runs", json=job).json()["id"]
    original_execute = worker.execute

    def interrupt_at_pilot(registry, ident):
        if registry.get(ident)["stage_name"] == "pilot":
            raise SystemExit(91)
        return original_execute(registry, ident)

    monkeypatch.setattr(worker, "execute", interrupt_at_pilot)
    with pytest.raises(SystemExit) as stop:
        run(first)
    assert stop.value.code == 91
    fingerprint = work.store.get(first)["approvals"]["research"]["fingerprint"]
    with work.store.db() as db:
        db.execute("UPDATE runs SET pid=99999999 WHERE id=?", (first,))
    monkeypatch.setattr(worker, "execute", original_execute)
    monkeypatch.setattr(work, "start", run)
    work.recover_builds()
    row = work.store.verify(first)
    assert row["status"] == "completed" and set(row["approvals"]) == {"research", "pilot", "dataset"}
    assert row["approvals"]["research"]["fingerprint"] == fingerprint
    assert all(a["actor"] == "automatic" for a in row["approvals"].values())
    assert api.post(path + "/dataset-runs", json=job).json()["id"] == first
    (first_version,) = api.get(path + "/datasets").json()
    version = first_version["id"]
    assert first_version["counts"] == {"train": 1, "validation": 1}
    assert api.get(path + "/runs/" + first).json()["dataset"] == version
    origin = work.catalog.dataset(role, version)
    items = api.get(path + f"/datasets/{version}/samples", params={"split": "train", "limit": 1}).json()
    (sample,) = items["items"]
    assert sample["receipt"]["audit"]["review_call"] and sample["evidence"][0]["quote"]
    revision_url = path + f"/datasets/{version}/revisions"
    edit = {"edits": {sample["id"]: [sample["messages"][0]["content"], "  这是保留空格的人工回答。  "]}}
    assert api.post(revision_url, json={"deletions": [sample["id"]]}).status_code == 422
    new = api.post(revision_url, json=edit).json()
    assert new["parent"] == version and new["changes"]["edited"] == 1
    assert api.post(revision_url, json=edit).json()["id"] == new["id"]
    assert api.post("/api/v1/roles/amiya" + f"/datasets/{version}/revisions", json=edit).status_code == 422
    parent = work.catalog.dataset(role, new["id"])
    export = tmp_path / "export"
    export.mkdir()
    with checked_paths(parent) as paths:
        materialize_records(export, paths)
    restored = checkout_version(parent, tmp_path / "checkout")
    assert {p.stem: file_hash(p) for p in restored.iterdir()} == parent["hashes"]
    with pytest.raises(ValueError, match="已存在"):
        checkout_version(parent, restored)
    download = api.get(path + f"/datasets/{parent['id']}/export/train", headers={"Range": "bytes=0-15"})
    assert download.status_code == 206 and download.content == (restored / "train.jsonl").read_bytes()[:16]
    (saved,) = read_rows(export / "train.jsonl")
    assert saved["human_reviewed"] and saved["review"]["accepted"] and saved["supervision"] == "all_assistant"
    assert saved["messages"][1]["content"] == edit["edits"][sample["id"]][1]
    with checked_paths(origin) as paths:
        assert {k: file_hash(p) for k, p in paths.items()} == origin["hashes"]

    agent.mode = "budget"
    second = api.post(path + "/dataset-runs", json={**job, "request_id": "second"}).json()
    assert second["status"] == "completed"
    partial, edited, initial = api.get(path + "/datasets").json()
    assert [edited["id"], initial["id"]] == [new["id"], version]
    assert partial["parent"] == new["id"] and partial["changes"]["status"] == "partial"
    assert partial["changes"]["added"] == {"train": 1, "validation": 0}
    assert partial["changes"]["missing"] == {"train": 0, "validation": 1}
    delete = api.post(
        path + f"/datasets/{partial['id']}/revisions", json={"deletions": [sample["id"]]}
    ).json()
    assert delete["changes"]["deleted"] == 1 and delete["counts"] == {"train": 1, "validation": 1}
    agent.mode = "initial"
    monkeypatch.setattr(work, "start", lambda *_: None)
    rejected = api.post(
        path + "/dataset-runs", json={**job, "parent_dataset_id": delete["id"], "request_id": "rejected"}
    ).json()
    with pytest.raises(SystemExit):
        run(rejected["id"])
    last = work.store.get(rejected["id"])
    assert last["status"] == "failed"
    assert len(api.get(path + "/datasets").json()) == 4
    report = work.workspace.run(role, last["id"])["build_report"]
    assert report["added"] == {"train": 0, "validation": 0} and report["rejected"]


@pytest.mark.parametrize("provided, expected_searches", [(0, 1), (1, 1), (3, 0)])
def test_gaps_search_only_after_local_evidence_and_resume(tmp_path, monkeypatch, provided, expected_searches):
    from persona_data.loom.store import write_json
    from persona_loom import research
    from persona_loom.contracts import RunSpec

    files = [tmp_path / f"{i}.txt" for i in range(3)]
    for i, file in enumerate(files):
        file.write_text(f"独立来源{i}\n星灯：山脚有第{i}盏灯。")
    root = tmp_path / "run"
    write_json(
        root / "identity.json",
        {"candidates": [{"name": "星灯", "world": "原创", "aliases": []}], "selected": 0},
    )
    urls = {f"https://source.invalid/{i}": file for i, file in enumerate(files)}
    original = research.capture
    monkeypatch.setattr(
        research, "capture", lambda folder, loc, client: original(folder, str(urls.get(loc, loc)), client)
    )
    agent = IncrementalTeacher()
    prompts = []

    class Search:
        def discover(self, prompt):
            assert list((root / "extractions").glob("*.json")) or not provided
            assert "补充原文资料" in prompt
            prompts.append(prompt)
            return {"urls": list(urls)[provided:], "summary": "搜索摘要永远不能成为证据。"}

    spec = RunSpec(
        kind="dataset",
        build_mode="auto",
        search_policy="gaps",
        character="星灯",
        world="原创",
        sources=[str(f) for f in files[:provided]],
        train_count=1,
        validation_count=1,
        source_entries=[{"kind": "guidance", "id": "guide", "value": "补充原文资料"}],
    )
    report = research.collect(root, spec, agent, Search())
    assert report["ready"] and len(prompts) == expected_searches
    assert all("摘要" not in e["quote"] for e in report["evidence"])
    (root / "research.json").unlink()
    assert research.collect(root, spec, agent, Search())["evidence"] == report["evidence"]
    assert len(prompts) == expected_searches


def test_rehosted_source_inherits_parent_partition(tmp_path):
    from persona_data.loom.store import write_json
    from persona_loom.research import inherit_partitions

    original = tmp_path / "source.txt"
    text = "".join(f"第{i}页记载了各地不同的原始记录。" for i in range(80))
    original.write_text(text)
    mirror = tmp_path / "mirror.txt"
    mirror.write_text("转载页面加了标题。\n" + text)
    write_json(
        tmp_path / "parent-context.json",
        {
            "documents": [
                {
                    "text_file": str(original),
                    "text_sha256": file_hash(original),
                    "group": "old",
                    "url": "https://old.invalid/source",
                }
            ]
        },
    )
    candidate = {
        "group": "new",
        "url": "https://mirror.invalid/page",
        "text_file": mirror.name,
        "text_sha256": file_hash(mirror),
    }
    fixed = {}
    inherit_partitions(tmp_path, [candidate], fixed, {"old": "validation"})
    assert fixed == {"new": "validation"}
    with pytest.raises(ValueError, match="分区冲突"):
        inherit_partitions(tmp_path, [candidate], {"new": "train"}, {"old": "validation"})
