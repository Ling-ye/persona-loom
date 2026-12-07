import json
import sqlite3
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from persona_data.loom.store import file_hash
from persona_loom import hub_archive, hub_backup


class FakeHub:
    def __init__(self):
        self.private = True
        self.head = "initial"
        self.versions = {"initial": {}}
        self.tags = {}

    def create_repo(self, *_args, **kwargs):
        assert kwargs["private"] is True

    def repo_info(self, _repo, *, repo_type, revision=None):
        return SimpleNamespace(private=self.private, sha=self.tags[revision] if revision else self.head)

    def list_repo_refs(self, _repo, **_kwargs):
        return SimpleNamespace(tags=[SimpleNamespace(name=k, target_commit=v) for k, v in self.tags.items()])

    def list_repo_files(self, _repo, *, revision, **_kwargs):
        return list(self.versions[revision]) + [".gitattributes"]

    def create_commit(self, _repo, *, operations, parent_commit, **_kwargs):
        assert parent_commit == self.head
        self.head = str(len(self.versions))
        self.versions[self.head] = {op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in operations}
        return SimpleNamespace(oid=self.head)

    def create_tag(self, _repo, *, tag, revision, **_kwargs):
        self.tags.setdefault(tag, revision)


def test_private_release_retry_and_conflict(tmp_path, monkeypatch):
    api = FakeHub()
    source = tmp_path / "source"
    source.mkdir()
    artifact = source / "train.jsonl"
    artifact.write_bytes(b'{}\n')

    def download(repo, kind, commit, files, destination, token):
        import hashlib
        assert {n: hashlib.sha256(b).hexdigest() for n, b in api.versions[commit].items()} == files

    monkeypatch.setattr(hub_archive, "verify_download", download)
    def publish():
        return hub_archive.publish_private(api, "dummy", "tester/test", "dataset", "v1", source, tmp_path)
    first = publish()
    assert first == publish() and len(api.versions) == 2
    api.private = False
    with pytest.raises(ValueError, match="private"):
        publish()
    api.private = True
    artifact.write_bytes(b"changed")
    with pytest.raises((AssertionError, ValueError)):
        publish()
    assert api.tags == {"v1": first["commit"]}


def test_recover_external_splits_with_identical_names(tmp_path):
    import shutil

    if not shutil.which("gpg"):
        pytest.skip("GnuPG required")
    home = tmp_path / "old"
    home.mkdir()
    paths = {}
    for key in ("development", "heldout"):
        p = tmp_path / key / "cases.jsonl"
        p.parent.mkdir()
        p.write_text(key)
        paths[key] = str(p)
    row = {"id": "v1", "paths": paths, "hashes": {k: file_hash(p) for k, p in paths.items()}}
    with sqlite3.connect(home / "runs.sqlite") as db:
        for table in ("datasets", "eval_suites"):
            db.execute(f"CREATE TABLE {table} (id TEXT, payload TEXT)")
        db.execute("INSERT INTO datasets VALUES (?,?)", ("v1", json.dumps(row)))
        db.execute("INSERT INTO eval_suites VALUES (?,?)", ("q", json.dumps({"path": paths["heldout"]})))
    archive = tmp_path / "original.tar.xz"
    with tarfile.open(archive, "w:xz") as t:
        t.add(home / "runs.sqlite", arcname="runs.sqlite")
    key, encrypted, restored = (tmp_path / n for n in ("key", "backup.gpg", "restored"))
    hub_backup.create(archive, home, key, encrypted)
    assert hub_backup.restore(encrypted, key, restored) == {"dataset_versions": 1, "verified_files": 2}
    ds, = hub_backup.dataset_rows(restored / "runs.sqlite")
    for split, p in ds["paths"].items():
        assert Path(p).is_relative_to(restored) and Path(p).read_text() == split
    with sqlite3.connect(restored / "runs.sqlite") as db:
        assert json.loads(db.execute("SELECT payload FROM eval_suites").fetchone()[0])["path"] == ds["paths"]["heldout"]
