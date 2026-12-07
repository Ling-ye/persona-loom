"""Immutable dataset files backed by a shared, content-addressed block store."""

import hashlib
import json
import os
import shutil
import sqlite3
import zlib
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from persona_data.loom.store import file_hash
from persona_data.models import digest

MANIFEST = "dataset-snapshot.json"
OBJECTS = "dataset-objects.sqlite"
FORMAT = "persona-loom-dataset-v1"


def blocks(path):
    with path.open("rb") as source:
        if path.suffix == ".jsonl":
            yield from source
            return
        # Content-defined line boundaries keep later JSON blocks reusable after an insertion.
        block = bytearray()
        for line in source:
            block.extend(line)
            if len(block) >= 32768 or (len(block) >= 2048 and zlib.crc32(line) % 16 == 0):
                yield bytes(block)
                block.clear()
        if block:
            yield bytes(block)


def store_files(root, paths, hashes):
    with closing(sqlite3.connect(root / OBJECTS, timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS blocks (id BLOB PRIMARY KEY, data BLOB NOT NULL) WITHOUT ROWID")
        db.execute("CREATE TABLE IF NOT EXISTS files (id TEXT PRIMARY KEY, blocks BLOB NOT NULL) WITHOUT ROWID")
        for key, path in paths.items():
            expected = hashes[key]
            if file_hash(path) != expected:
                raise ValueError(f"数据集文件指纹已改变 {path}")
            if db.execute("SELECT 1 FROM files WHERE id=?", (expected,)).fetchone():
                continue
            layout = bytearray()
            for block in blocks(path):
                ident = hashlib.sha256(block).digest()
                layout.extend(ident)
                if not db.execute("SELECT 1 FROM blocks WHERE id=?", (ident,)).fetchone():
                    db.execute("INSERT INTO blocks VALUES(?,?)", (ident, zlib.compress(block)))
            db.execute("INSERT INTO files VALUES(?,?)", (expected, bytes(layout)))


def restore(db, fingerprint, output=None):
    row = db.execute("SELECT blocks FROM files WHERE id=?", (fingerprint,)).fetchone()
    if row is None or len(row[0]) % 32:
        raise ValueError(f"数据集文件索引缺失或损坏 {fingerprint}")
    checksum = hashlib.sha256()
    for pos in range(0, len(row[0]), 32):
        key = row[0][pos:pos + 32]
        entry = db.execute("SELECT data FROM blocks WHERE id=?", (key,)).fetchone()
        if entry is None:
            raise ValueError(f"数据集内容块缺失 {key.hex()}")
        try:
            block = zlib.decompress(entry[0])
        except zlib.error as exc:
            raise ValueError(f"数据集内容块损坏 {key.hex()}") from exc
        checksum.update(block)
        if output is not None:
            output.write(block)
    if checksum.hexdigest() != fingerprint:
        raise ValueError(f"数据集还原指纹不符 {fingerprint}")


@contextmanager
def reader(root):
    uri = (root / OBJECTS).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=60)) as db:
        db.execute("BEGIN")
        yield db


def manifest(value):
    return {"format": FORMAT, "id": value["id"], "parent": value.get("parent", ""),
            "files": {Path(p).name: value["hashes"][k] for k, p in value["paths"].items()}}


def load_manifest(directory):
    return json.loads((directory / MANIFEST).read_text(encoding="utf-8"))


def sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(directory, info, *, mtime=None):
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with name.open("wb") as out:
            out.write(json.dumps(info, sort_keys=True).encode())
            out.flush()
            if mtime is not None:
                os.utime(name, ns=(mtime, mtime))
            os.fsync(out.fileno())
        name.replace(directory / MANIFEST)
        sync_dir(directory)
    finally:
        name.unlink(missing_ok=True)


def publish_new(final, paths, value, staging):
    info = manifest(value)
    store_files(final.parent, paths, value["hashes"])
    with reader(final.parent) as db:
        for fingerprint in set(info["files"].values()):
            restore(db, fingerprint)
    directory = staging / "snapshot"
    directory.mkdir()
    publish(directory, info)
    try:
        directory.rename(final)
    except OSError:
        # Concurrent or retried freeze of the same approval. Never replace another snapshot.
        if (final / MANIFEST).is_file():
            if load_manifest(final) != info:
                raise ValueError("同一数据集审批对应了不同内容。")
        elif not final.is_dir() or any(file_hash(final / n) != h for n, h in info["files"].items()):
            raise
    else:
        sync_dir(final.parent)


@contextmanager
def open_files(paths, hashes):
    """Expose verified ordinary paths only for the duration of the caller's checkout."""
    with ExitStack() as stack:
        resolved, manifests, readers = {}, {}, {}
        connections = stack.enter_context(ExitStack())
        checkout = None
        for key, logical in paths.items():
            path = Path(logical)
            directory = path.parent
            if directory not in manifests:
                try:
                    manifests[directory] = load_manifest(directory)
                except FileNotFoundError:
                    manifests[directory] = None
            info = manifests[directory]
            # A concurrent compaction may unlink a managed loose file after validation.
            managed = directory.parent.name == "datasets" and len(directory.name) == 64
            if info is None and not managed:
                if not path.is_file() or file_hash(path) != hashes[key]:
                    raise ValueError(f"已审核数据集文件缺失或改变 {key}")
                resolved[key] = path
                continue
            if checkout is None:
                checkout = Path(stack.enter_context(TemporaryDirectory()))
            target = checkout / str(len(resolved)) / path.name
            target.parent.mkdir()
            if info is None:
                try:
                    shutil.copyfile(path, target)
                except FileNotFoundError:
                    if not (directory / MANIFEST).is_file():
                        raise ValueError(f"已审核数据集文件缺失 {key}") from None
                    info = manifests[directory] = load_manifest(directory)
                else:
                    if file_hash(target) != hashes[key]:
                        raise ValueError(f"已审核数据集文件已改变 {key}")
                    resolved[key] = target
                    continue
            if info.get("format") != FORMAT or info["files"].get(path.name) != hashes[key]:
                raise ValueError(f"数据集清单与审核指纹不符 {key}")
            root = directory.parent
            if root not in readers:
                readers[root] = connections.enter_context(reader(root))
            with target.open("wb") as out:
                restore(readers[root], hashes[key], out)
            resolved[key] = target
        connections.close()
        yield resolved


def managed_snapshots(catalog):
    root = (catalog.store.home / "datasets").resolve()
    with catalog.store.db() as db:
        versions = [json.loads(row[0]) for row in db.execute("SELECT payload FROM datasets")]
    for value in versions:
        paths = {k: Path(p) for k, p in value["paths"].items()}
        directory = root / digest([value["role"], value.get("parent", ""), value["approval"]])
        if not paths or any(p.parent != directory or p.stem != k for k, p in paths.items()):
            yield None, paths, value
            continue
        if directory.resolve() != directory or any(p.is_symlink() for p in paths.values()):
            raise ValueError(f"数据集路径指向外部位置 {directory}")
        yield directory, paths, value


def preview_compaction(catalog):
    """Pack real contents in independent scratch storage, without publishing to the source."""
    count = external = files = original = 0
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "datasets"
        root.mkdir()
        for directory, paths, value in managed_snapshots(catalog):
            if directory is None:
                external += 1
                continue
            with open_files(paths, value["hashes"]) as sources, TemporaryDirectory(dir=root) as staging:
                publish_new(root / directory.name, sources, value, Path(staging))
                original += sum(p.stat().st_size for p in sources.values())
            files += len(paths)
            count += 1
        packed = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return {"snapshots_verified": count, "files_verified": files, "externally_referenced_versions": external,
            "approved_file_bytes": original, "packed_file_bytes": packed}


def compact(catalog):
    count = removed = reclaimed = external = 0
    for directory, paths, value in managed_snapshots(catalog):
        if directory is None:
            external += 1
            continue
        # Serialize maintenance on this snapshot, including retries from another CLI.
        with catalog.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            files, size = compact_snapshot(directory, paths, value)
        count += 1
        removed += files
        reclaimed += size
    return {"snapshots_verified": count, "loose_files_removed": removed, "loose_bytes_removed": reclaimed,
            "externally_referenced_versions": external}


def compact_snapshot(directory, paths, value):
    info = manifest(value)
    marker = directory / MANIFEST
    if marker.exists():
        if load_manifest(directory) != info:
            raise ValueError(f"版本清单不匹配 {directory}")
    else:
        store_files(directory.parent, paths, value["hashes"])
        sync_dir(directory.parent)
    # Verify the reconstructed files against the approved SHA before reclaiming any loose copies.
    with reader(directory.parent) as db:
        for fingerprint in set(info["files"].values()):
            restore(db, fingerprint)
    if not marker.exists():
        mtime = paths["dialogues"].stat().st_mtime_ns if "dialogues" in paths else None
        publish(directory, info, mtime=mtime)
    removed = size = 0
    for k, path in paths.items():
        if path.is_file():
            if file_hash(path) != value["hashes"][k]:
                raise ValueError(f"保留指纹不符的原文件 {path}")
            size += path.stat().st_size
            path.unlink()
            removed += 1
    if removed:
        sync_dir(directory)
    return removed, size
