import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from persona_data.models import digest
from persona_loom.catalog import Catalog
from persona_loom.dataset_storage import (
    MANIFEST,
    OBJECTS,
    compact,
    open_files,
    preview_compaction,
    publish_new,
)
from persona_loom.datasets import put_dataset
from persona_loom.state import RunStore


def snapshot(catalog, approval, records, parent="", *, loose=False):
    root = catalog.store.home / "datasets"
    root.mkdir(exist_ok=True)
    directory = root / digest(["role", parent, approval])
    value = {"id": approval, "parent": parent, "role": "role", "approval": approval,
             "paths": {}, "hashes": {}}
    with TemporaryDirectory(dir=root) as tmp:
        files = {}
        for name, data in records.items():
            path = Path(tmp) / name
            path.write_bytes(data)
            files[path.stem] = path
            value["paths"][path.stem] = str(directory / name)
            value["hashes"][path.stem] = hashlib.sha256(data).hexdigest()
        if loose:
            directory.mkdir()
            for p in files.values():
                p.rename(directory / p.name)
        else:
            publish_new(directory, files, value, Path(tmp))
    with catalog.store.db() as db:
        put_dataset(db, value)
    return value


def assert_checkout(version, expected):
    with open_files(version["paths"], version["hashes"]) as paths:
        assert {p.name: p.read_bytes() for p in paths.values()} == expected


def test_branch_edit_delete_reorder_and_concurrent_retry(tmp_path):
    catalog = Catalog(RunStore(tmp_path))
    rows = [f'{{"id":{i},"text":"中文空格  "}}\r\n'.encode() for i in range(200)]
    def records(lines):
        return {"records.jsonl": b"".join(lines), "train.jsonl": b"".join(lines[::2]), "heldout.jsonl": b""}
    root = snapshot(catalog, "first", records(rows))
    edit = [*rows[:-1], b'{"edited":true}']
    branch = list(reversed(rows[1:]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(snapshot, catalog, name, records(lines), root["id"])
                   for name, lines in (("second", edit), ("branch", branch), ("second", edit))]
        child, fork, retry = [f.result() for f in futures]
    assert retry == child
    with sqlite3.connect(tmp_path / "datasets" / OBJECTS) as db:
        assert db.execute("SELECT count(*) FROM blocks").fetchone()[0] == len(rows) + 1
    for version, lines in ((root, rows), (child, edit), (fork, branch)):
        path = Path(version["paths"]["records"])
        assert [p.name for p in path.parent.iterdir()] == [MANIFEST]
        assert_checkout(version, records(lines))


def test_compaction_recovery_and_pinned_legacy_reader(tmp_path, monkeypatch):
    catalog = Catalog(RunStore(tmp_path))
    records = {"train.jsonl": b'{"v":1}\n', "receipts.json": b' { "v": 1 }\r\n'}
    version = snapshot(catalog, "first", records, loose=True)
    loose = Path(version["paths"]["train"])
    preview = preview_compaction(catalog)
    assert preview["files_verified"] == 2 and preview["approved_file_bytes"] == sum(map(len, records.values()))
    assert preview["packed_file_bytes"] > 0 and loose.exists()
    assert not (loose.parent.parent / OBJECTS).exists() and not (loose.parent / MANIFEST).exists()
    original_unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == loose:
            raise OSError("interrupted after manifest publication")
        return original_unlink(path, *args, **kwargs)

    with open_files(version["paths"], version["hashes"]) as pinned:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", interrupt)
            with pytest.raises(OSError, match="interrupted"):
                compact(catalog)
        assert loose.is_file() and (loose.parent / MANIFEST).is_file()
        assert_checkout(version, records)
        remaining = sum(Path(p).exists() for p in version["paths"].values())
        assert compact(catalog)["loose_files_removed"] == remaining
        assert pinned["train"].read_bytes() == records["train.jsonl"]
    assert not pinned["train"].exists()
    assert compact(catalog)["loose_files_removed"] == 0

    with sqlite3.connect(tmp_path / "datasets" / OBJECTS) as db:
        db.execute("DELETE FROM blocks")
    with pytest.raises(ValueError, match="内容块缺失"):
        assert_checkout(version, records)


def test_changed_legacy_file_stays_in_place_and_external_binding_is_skipped(tmp_path):
    catalog = Catalog(RunStore(tmp_path))
    records = {"train.jsonl": b'{}\n', "heldout.jsonl": b''}
    version = snapshot(catalog, "root", records, loose=True)
    path = Path(version["paths"]["train"])
    external = tmp_path / "archived-run.jsonl"
    external.write_bytes(records["train.jsonl"])
    with catalog.store.db() as db:
        put_dataset(db, {**version, "id": "external", "paths": {"train": str(external)}})
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="指纹已改变"):
        compact(catalog)
    assert not (path.parent / MANIFEST).exists()
    assert path.read_bytes() == b"changed"
    path.write_bytes(records["train.jsonl"])
    assert compact(catalog)["externally_referenced_versions"] == 1
    assert_checkout(version, records)
    assert external.read_bytes() == records["train.jsonl"]
