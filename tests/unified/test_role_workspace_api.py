import json

from fastapi.testclient import TestClient

from persona_data.loom.store import write_json
from persona_loom.contracts import RunSpec, StageResult
from persona_loom.eval_suites import ImportSuite
from persona_loom.http_api import build_app
from persona_loom.service import Workbench
from persona_loom.source_library import local_path


def test_role_source_selection_and_independent_request(tmp_path, monkeypatch):
    work = Workbench(tmp_path)
    client = TestClient(build_app(work), base_url="http://127.0.0.1")
    role = "/api/v1/roles/isekaijoucho"
    assert client.get(role + "/sources", headers={"Host": "other.example"}).status_code == 403
    original = tmp_path / "reference.txt"
    original.write_text("原文")
    src = client.post(role + "/sources", json={"kind": "file", "value": str(original)}).json()
    hint = client.post(role + "/sources", json={"kind": "guidance", "value": "查找公开访谈和自述"}).json()
    selection = {"source_ids": [src["id"]], "excluded_sources": []}
    assert client.patch(role + "/view", json=selection).json()["source_ids"] == [src["id"]]
    assert client.get(role + "/versions").json()["view"]["source_ids"] == [src["id"]]
    assert client.patch("/api/v1/roles/amiya/view", json=selection).status_code == 422
    assert work.store.list() == []
    monkeypatch.setattr(work, "start", lambda rid: None)
    spec = {"source_ids": [hint["id"]], "request_id": "capture-one"}
    result = client.post(role + "/dataset-runs", json=spec)
    assert result.status_code == 202
    rid = result.json()["id"]
    assert client.post(role + "/dataset-runs", json=spec).json()["id"] == rid
    row = work.store.get(rid)
    assert row["stage_name"] == "research" and row["spec"]["sources"] == [] and row["spec"]["model"] == ""
    assert row["spec"]["supplement_web"] and row["spec"]["source_entries"] == [hint]
    choices = client.get("/api/v1/roles").json()["search_models"]
    assert choices[0] == row["spec"]["search_model"] == "gpt-6.1-sol"
    selected = client.post(role + "/dataset-runs", json={"source_ids": [hint["id"]], "search_model": "gpt-4.1"})
    assert work.store.get(selected.json()["id"])["spec"]["search_model"] == "gpt-4.1"
    assert client.post(role + "/dataset-runs", json={**spec, "source_ids": [src["id"]]}).status_code == 422
    assert client.get("/api/v1/roles/amiya/sources/" + src["id"]).status_code == 422
    assert client.get("/api/v1/roles/amiya/runs/" + rid).status_code == 422
    assert str(local_path(r"C:\资料\采访.txt")) == "/mnt/c/资料/采访.txt"
    assert str(local_path(r"\\wsl.localhost\Ubuntu-24.04\home\资料")) == "/home/资料"


def test_frozen_custom_suite_import_is_role_owned_and_validated_per_line(tmp_path):
    work = Workbench(tmp_path)
    library = work.workspace.suites
    q = {"id": "one", "users": ["说说下一步怎么做。"], "criteria": "下一步可执行"}
    request = ImportSuite(name="日常", jsonl=json.dumps(q, ensure_ascii=False))
    duplicate = request.model_copy(
        update={
            "jsonl": request.jsonl
            + "\n"
            + request.jsonl
            + '\n{"id":"x","users":["问个问题"],"evidence_ids":["absent"]}'
        }
    )
    assert [r["line"] for r in library.import_jsonl("amiya", duplicate)["errors"]] == [2, 3]
    preview = library.import_jsonl("amiya", request)
    assert not preview["frozen"] and not preview["errors"]
    saved = library.import_jsonl("amiya", request.model_copy(update={"confirm": preview["id"]}))
    assert (
        saved["frozen"]
        and library.cases(library.get("amiya", saved["id"]), "regression")[0]["users"] == q["users"]
    )
    import pytest

    with pytest.raises(ValueError):
        library.get("isekaijoucho", saved["id"])
    with pytest.raises(ValueError):
        library.import_jsonl(
            "amiya",
            request.model_copy(
                update={"jsonl": request.jsonl.replace("下一步", "下一项"), "confirm": preview["id"]}
            ),
        )


def test_dataset_approval_is_terminal_without_gpu_or_model(tmp_path, monkeypatch):
    work = Workbench(tmp_path)
    work.catalog.resolve_role("星灯", "原创", create=True)
    spec = RunSpec(
        kind="dataset", character="星灯", world="原创", sources=[str(tmp_path)], supplement_web=False
    )
    run = work.create(spec)
    with work.store.db() as db:
        from persona_loom.contracts import STAGES

        db.execute("UPDATE runs SET stage=? WHERE id=?", (STAGES.index("dataset"), run))
    root = work.store.directory(run)
    write_json(root / "checked.json", {"count": 2})
    lease = work.store.claim(run)
    work.store.finish(
        run, lease, StageResult(stage="dataset", summary={}, artifacts={"audit": "checked.json"})
    )
    rid = work.store.get(run)["spec"]["role_id"]
    monkeypatch.setattr(
        "persona_loom.datasets.run_dataset",
        lambda cat, row, fp: {
            "role": rid,
            "id": "dataset-one",
            "name": "已审核",
            "approval": fp,
            "counts": {"train": 1, "validation": 1},
        },
    )
    monkeypatch.setattr(
        work, "start", lambda *_: (_ for _ in ()).throw(AssertionError("unexpected next stage"))
    )
    fp = work.store.get(run)["results"]["dataset"]["fingerprint"]
    assert work.workspace.approve(rid, run, fp)["status"] == "completed"
    assert work.catalog.dataset(rid, "dataset-one")["approval"] == fp
    assert not (root / "model.json").exists()


def test_collection_tracks_documents_errors_and_keeps_older_snapshot(tmp_path):
    work = Workbench(tmp_path / "home")
    w = work.workspace
    file = tmp_path / "body.txt"
    file.write_text("角色原文")
    source = w.sources.register("amiya", "file", str(file))
    guide = w.sources.register("amiya", "guidance", "查访谈")
    spec = RunSpec(
        kind="dataset",
        role_id="amiya",
        character="阿米娅",
        world="泰拉",
        sources=[str(file)],
        source_entries=[source, guide],
    )
    from persona_data.loom.store import file_hash

    for index in range(2):
        run = work.create(spec)
        root = work.store.directory(run)
        (root / "normalized.txt").write_text("快照" + str(index))
        url = "https://example.org/interview"
        docs = [
            {
                "id": "doc",
                "url": file.as_uri(),
                "input_location": str(file),
                "title": "快照",
                "text_file": "normalized.txt",
                "text_sha256": file_hash(root / "normalized.txt"),
            }
        ]
        report = {
            "documents": docs,
            "discoveries": [{"urls": [url], "source_ids": [guide["id"]]}],
            "failures": [{"location": url, "reason": "无法取得原文"}],
            "evidence": [{"id": "q", "document_id": "doc", "quote": "快照"}],
        }
        write_json(root / "research.json", report)
        work.store.finish(
            run,
            work.store.claim(run),
            StageResult(stage="research", summary={}, artifacts={"research": "research.json"}),
        )
        if index == 0:
            first = run
    items = {s["id"]: s for s in w.sources.list("amiya")}
    assert items[guide["id"]]["status"] == "采集失败"
    assert items[source["id"]]["evidence"] == 1
    detail = w.sources.detail("amiya", source["id"], first, "doc")
    assert detail["text"] == "快照0" and len(detail["snapshots"]) == 2
    assert w.sources.detail("amiya", guide["id"])["links"] == ["https://example.org/interview"]


def test_guidance_is_discovered_without_becoming_source_text(tmp_path):
    from persona_loom.research import collect

    class Search:
        prompts = []

        def discover(self, prompt):
            self.prompts.append(prompt)
            return {"urls": [], "summary": "只有摘要，没有取得原文"}

    search = Search()
    work = Workbench(tmp_path / "home")
    item = work.workspace.sources.register("isekaijoucho", "guidance", "请找公开的自述采访")
    spec = RunSpec(
        kind="dataset", character="异世界情绪", world="神椿", source_entries=[item], search_rounds=1
    )
    root = tmp_path / "capture"
    write_json(
        root / "identity.json",
        {"candidates": [{"name": spec.character, "world": spec.world, "aliases": []}], "selected": 0},
    )
    report = collect(root, spec, None, search)
    assert len(search.prompts) == 1 and item["value"] in search.prompts[0]
    assert report["discoveries"][0]["source_ids"] == [item["id"]]
    assert report["evidence"] == [] and not report["ready"]


def test_older_jsonl_capture_recovers_local_input_from_verified_receipt(tmp_path):
    from persona_data.loom.store import file_hash
    from persona_data.models import digest
    from persona_loom.source_library import recorded_inputs

    # The embedded document URL differs from the path the user originally selected.
    original = str(tmp_path / "reference.jsonl")
    folder = tmp_path / "sources" / digest(original)[:24]
    folder.mkdir(parents=True)
    content = folder / "original.raw"
    content.write_bytes(b'{"url":"https://example.org/interview","text":"one"}')
    document = {
        "id": "doc",
        "text_file": str((folder / "doc.txt").relative_to(tmp_path)),
        "text_sha256": digest("one"),
        "url": "https://example.org/interview",
    }
    write_json(
        folder / "capture.json",
        {"location": original, "documents": [document], "raw_sha256": file_hash(content)},
    )
    assert recorded_inputs(tmp_path, [document]) == {"doc": original}
    content.write_bytes(b"changed")
    assert recorded_inputs(tmp_path, [document]) == {}


def test_wsl_proxy_fallback_lives_only_in_worker(monkeypatch):
    import os
    from contextlib import contextmanager

    from persona_loom import worker_network

    for key in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:7897")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setattr(worker_network.shutil, "which", lambda _: "node.exe")

    def unreachable(*_, **__):
        raise OSError("Windows loopback is separate")

    calls = []

    @contextmanager
    def relay(node, port):
        calls.append((node, port))
        yield 32123

    monkeypatch.setattr(worker_network.socket, "create_connection", unreachable)
    monkeypatch.setattr(worker_network, "_relay", relay)
    with worker_network.windows_worker_proxy():
        assert os.environ["http_proxy"] == os.environ["HTTPS_PROXY"] == "http://127.0.0.1:32123"
        assert calls == [("node.exe", 7897)]
    assert os.environ["http_proxy"] == os.environ["HTTPS_PROXY"] == "http://127.0.0.1:7897"


def test_series_keeps_comparison_groups_branches_and_repeats(tmp_path, monkeypatch):
    from persona_loom.catalog import put_version

    work = Workbench(tmp_path)
    w = work.workspace
    role = "amiya"
    versions = ["a" * 32, "b" * 32, "c" * 32]
    with work.store.db() as db:
        for i, vid in enumerate(versions):
            put_version(
                db,
                {
                    "id": vid,
                    "role": role,
                    "base": {"sha256": "base"},
                    "files": {},
                    "missing": [],
                    "created": str(i),
                    "parent": versions[0] if i == 1 else None,
                },
            )
    req = ImportSuite(name="对照", jsonl='{"id":"q","users":["有什么办法？"]}')
    suite = w.suites.import_jsonl(role, req)
    w.suites.import_jsonl(role, req.model_copy(update={"confirm": suite["id"]}))
    times = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]
    rows = [
        {"id": str(i), "version": versions[v], "suite_id": suite["id"]} for i, v in enumerate([0, 1, 1, 2, 1])
    ]
    monkeypatch.setattr(w.assessments, "records", lambda role: rows)

    def detail(role, ident, transcripts):
        idx = int(ident)
        return {
            "completed_at": times[idx],
            "parts": {
                "regression": {
                    "suite_id": suite["id"],
                    "group": "new" if idx == 4 else "same",
                    "basis": {"judge": "changed" if idx == 4 else "original"},
                    "counts": {"overall": idx % 2},
                    "total": 1,
                    "complete": True,
                }
            },
        }

    monkeypatch.setattr(w.assessments, "detail", detail)
    series = w.assessments.series(role, suite["id"], "regression", versions[1], "versions", "overall")
    by_group = {g["group"]: g for g in series}
    assert {p["report"] for p in by_group["same"]["points"]} == {"0", "2", "3"}
    assert by_group["same"]["edges"] == [["0", "2"]]
    assert by_group["new"]["edges"] == []
    timeline = w.assessments.series(role, suite["id"], "regression", versions[1], "time", "overall")
    assert timeline[0]["edges"] == [["1", "2"]]
