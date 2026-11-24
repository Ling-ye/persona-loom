import json
from pathlib import Path

import pytest

from persona_data.loom.store import write_json
from persona_loom.catalog import Catalog, adapter_files, approve_version, put_version
from persona_loom.contracts import STAGES, RunSpec, StageResult
from persona_loom.layers import LAYERS
from persona_loom.reference_inputs import parse_reference_inputs
from persona_loom.service import Workbench
from persona_loom.state import RunStore


def version(tmp_path, ident, role="amiya", base="base-hash", parent=None):
    root = tmp_path / ident
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "adapter_config.json").write_text("{}")
    (root / "adapter_model.safetensors").write_bytes(ident.encode())
    return {
        "id": ident,
        "name": ident,
        "role": role,
        "run_id": ident,
        "created": ident,
        "base": {"sha256": base, "path": str(root)},
        "parent": parent,
        "adapter": str(root),
        "files": adapter_files(root),
        "missing": [],
    }


def test_catalog_keeps_independent_heads_and_retains_racing_siblings(tmp_path):
    cat = Catalog(RunStore(tmp_path / "state"))
    first, winner, stale = [
        version(tmp_path, x, parent=None if x == "root" else "root") for x in ("root", "winner", "stale")
    ]
    with cat.store.db() as db:
        approve_version(db, first, "main", None)
    cat.favorite("amiya", "root")
    for item in (winner, stale):
        with cat.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            approve_version(db, item, "main", "root")
    assert cat.branches("amiya", "base-hash") == {"main": "winner"}
    assert cat.preference("amiya", "base-hash") == "root"
    cat.fork("amiya", "stale", "备选")
    with pytest.raises(ValueError, match="已存在"):
        cat.fork("amiya", "winner", "备选")
    for other in (version(tmp_path, "9b", base="9b"), version(tmp_path, "other", role="isekaijoucho")):
        with cat.store.db() as db:
            approve_version(db, other, "main", None)
    assert cat.branches("amiya", "9b") == {"main": "9b"}
    assert cat.branches("isekaijoucho", "base-hash") == {"main": "other"}
    assert len(cat.versions("amiya", "base-hash")) == 3
    with pytest.raises(ValueError):
        cat.version("isekaijoucho", "winner")
    Path(winner["adapter"], "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="指纹"):
        cat.version("amiya", "winner", verify=True)


def test_archive_versions_leaves_other_scopes_and_historical_references_intact(tmp_path):
    cat = Catalog(RunStore(tmp_path / "state"))
    old = version(tmp_path, "old")
    child = version(tmp_path, "child", parent="old")
    newest = version(tmp_path, "newest", parent="child")
    other_base = version(tmp_path, "other-base", base="different-base")
    other_role = version(tmp_path, "other-role", role="isekaijoucho")
    with cat.store.db() as db:
        for model in (old, child, newest, other_base, other_role):
            put_version(db, model)
    cat.favorite("amiya", "old")
    cat.remember("amiya", "version", "old")

    with pytest.raises(ValueError, match="指定角色和底座"):
        cat.archive_versions("amiya", "base-hash", ["old", "other-base"])
    assert len(cat.versions("amiya", "base-hash")) == 3

    for _ in range(2):
        cat.archive_versions("amiya", "base-hash", ["old"])
    visible = cat.versions("amiya", "base-hash")
    assert {item["id"] for item in visible} == {"child", "newest"}
    assert next(item for item in visible if item["id"] == "newest")["parent"] == "child"
    assert cat.version("amiya", "old", verify=True) == old
    assert len(cat.versions("amiya", "base-hash", include_archived=True)) == 3
    assert cat.preference("amiya", "base-hash") is None
    assert cat.view("amiya").get("version") is None
    with cat.store.db() as db:
        receipt = db.execute("SELECT payload FROM archived_versions WHERE id=?", ("old",)).fetchone()
        assert json.loads(receipt["payload"]) == old
        # A previous app process can still be running with the original INSERT.
        db.execute("INSERT OR IGNORE INTO versions SELECT id,role,base,payload,created FROM archived_versions")
        put_version(db, old)
        assert db.execute("SELECT id FROM versions WHERE id=?", ("old",)).fetchone() is None
    assert cat.versions("amiya", "different-base") == [other_base]
    assert cat.versions("isekaijoucho", "base-hash") == [other_role]


def test_roles_and_chats_survive_reopening_without_cross_role_access(tmp_path):
    work = Workbench(tmp_path / "state")
    cat = work.catalog
    assert cat.resolve_role("ヰ世界情緒", "神椿")["id"] == "isekaijoucho"
    assert cat.resolve_role("Amiya", "Arknights")["id"] == "amiya"
    different = cat.resolve_role("阿米娅", "另一个世界", create=True)
    assert different["id"] != "amiya"
    with pytest.raises(ValueError):
        cat.resolve_role("阿米娅")
    a = work.create({"character": "阿米娅", "world": "泰拉", "model": "base"})
    with pytest.raises(ValueError):
        cat.check_run(different["id"], a)
    v = version(tmp_path, "a1")
    with cat.store.db() as db:
        approve_version(db, v, "main", None)
    cat.remember("amiya", "version", v["id"])
    chat = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "博士。"}]
    cat.save_chat("amiya", "a1", [], chat)
    restored = Workbench(tmp_path / "state").catalog
    assert restored.view("amiya")["version"] == "a1"
    assert restored.conversation("amiya", "a1") == chat
    with pytest.raises(ValueError):
        restored.conversation(different["id"], "a1")
    with pytest.raises(ValueError, match="更新"):
        restored.save_chat("amiya", "a1", [], [])


def test_role_references_are_stored_as_distinct_sources_and_used_by_new_runs(tmp_path):
    work = Workbench(tmp_path / "state")
    first = "https://example.com/character"
    second = str(tmp_path / "带 空格,标点.txt")
    refs = parse_reference_inputs(json.dumps([f" {first} ", second, "", first]))
    with pytest.raises(ValueError, match="每行只填写一条参考资料"):
        parse_reference_inputs(json.dumps([first + "\n" + second]))
    profile = work.catalog.resolve_role("资料测试角色", create=True, references=refs)
    assert profile["world"] == ""
    rid = profile["id"]
    work = Workbench(tmp_path / "state")
    assert work.catalog.reference_sources(rid) == [first, second]
    assert work.catalog.reference_sources("amiya") == []
    inputs = {"role_id": rid, "character": profile["name"], "model": "base", "supplement_web": False}
    ident = work.create(inputs)
    assert work.store.get(ident)["spec"]["sources"] == [first, second]

    work.catalog.resolve_role(profile["name"], create=True, references=[second, "https://example.com/new"])
    assert work.catalog.reference_sources(rid) == [first, second, "https://example.com/new"]
    assert work.store.get(ident)["spec"]["sources"] == [first, second]
    override = work.create({**inputs, "sources": ["https://example.com/override"]})
    assert work.store.get(override)["spec"]["sources"] == ["https://example.com/override"]


def test_backend_defaults_and_existing_run_fingerprints(tmp_path, monkeypatch):
    work = Workbench(tmp_path)
    old = {
        "character": "X",
        "world": "Y",
        "model": "M",
        "teacher_model": "teacher",
        "search_model": "search",
        "supplement_web": False,
        "sources": ["local"],
    }
    run = work.create(old)
    assert work.store.get(run)["spec"]["teacher_backend"] == "codex"
    assert RunSpec.stored(old).teacher_backend == "openai"
    with work.store.db() as db:
        db.execute("UPDATE runs SET spec=? WHERE id=?", (json.dumps(old), run))
    result = StageResult(stage="identify", summary={"ok": True})
    lease = work.store.claim(run)
    work.store.finish(run, lease, result)
    fp = work.store.get(run)["results"]["identify"]["fingerprint"]
    work.store.approve(run, fp)
    child = work.revise(run, {"epochs": 1})
    assert work.store.get(child)["spec"]["teacher_backend"] == "openai"
    assert work.store.verify(run)["approvals"]["identify"]["fingerprint"] == fp
    assert [stage for layer in LAYERS for stage in layer.stages] == STAGES


def test_final_local_approval_and_stale_publication_preview(tmp_path):
    work = Workbench(tmp_path)
    run = work.create({"character": "X", "model": "M"})
    with work.store.db() as db:
        db.execute("UPDATE runs SET stage=? WHERE id=?", (STAGES.index("package"), run))
    lease = work.store.claim(run)
    work.store.finish(run, lease, StageResult(stage="package", summary={"files": []}))
    fp = work.store.get(run)["results"]["package"]["fingerprint"]
    write_json(work.store.directory(run) / "publish-target.json", {"unexpected": True})
    work.approve(run, fp)
    assert work.store.get(run)["status"] == "completed"
    with pytest.raises(ValueError):
        work.start(run)


def test_codex_offline_stage_keeps_configured_openai_key_out_of_child(tmp_path, monkeypatch):
    work = Workbench(tmp_path)
    work.credentials("local-test-key")
    run = work.create({"character": "X", "model": "M", "sources": ["local"], "supplement_web": False})
    child = {}
    monkeypatch.setattr("persona_loom.service.subprocess.Popen", lambda *a, **kw: child.update(kw["env"]))
    work.start(run)
    assert "OPENAI_API_KEY" not in child
    assert "HF_TOKEN" not in child


def test_exposure_survives_a_restart_and_repeated_questions_are_regression(tmp_path):
    from persona_data.loom.store import write_rows
    from persona_loom.evaluation import mark_exposure

    work = Workbench(tmp_path)
    spec = RunSpec(character="阿米娅", world="泰拉", model="M")
    snapshots = []
    for _ in range(2):
        run = work.create(spec)
        root = work.store.directory(run)
        for split in ("development", "heldout"):
            write_rows(
                root / "evaluation" / (split + ".jsonl"), [{"id": split, "users": ["question " + split]}]
            )
        row = work.store.get(run)
        value = mark_exposure(root, spec, work.store, row)
        assert mark_exposure(root, spec, Workbench(tmp_path).store, row) == value
        snapshots.append(value)
    assert snapshots[0]["heldout"]["kind"] == "first_use"
    assert snapshots[1]["heldout"]["kind"] == "regression"
    assert snapshots[0]["heldout"]["first_registered_run"] == snapshots[1]["heldout"]["first_registered_run"]
