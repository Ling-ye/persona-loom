"""Encrypt and restore a PersonaLoom dataset-history backup, including external dataset files."""

import argparse
import io
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from persona_data.loom.store import file_hash


def extract_files(archive, destination):
    seen = set()
    with tarfile.open(archive, "r:*") as source:
        for member in source:
            name = Path(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts or name in seen:
                raise ValueError(f"Unexpected backup entry: {name}")
            seen.add(name)
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)


def dataset_rows(index):
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Invalid backup catalog")
        return [json.loads(r[0]) for r in db.execute("SELECT payload FROM datasets")]


def gpg(action, key, source, target):
    with TemporaryDirectory() as home:
        command = ["gpg", "--homedir", home, "--batch", "--no-symkey-cache", "--pinentry-mode", "loopback",
                   "--passphrase-file", str(key), "--output", str(target)]
        opts = ["--symmetric", "--cipher-algo", "AES256", "--compress-algo", "none"] if action == "encrypt" else ["--decrypt"]
        subprocess.run(command + opts + [str(source)], check=True)


def create(source, home, key, output):
    """The source is the previously verified loose snapshots + runs.sqlite backup."""
    if output.exists():
        raise ValueError("Backup destination exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not key.exists():
        fd = os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as secret:
            secret.write(secrets.token_urlsafe(48) + "\n")
    if key.stat().st_size < 32:
        raise ValueError("Invalid local recovery key")
    home = home.resolve()
    with TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp).resolve()
        original = scratch / "original"
        extract_files(source, original)
        mapping = {}
        archive = scratch / "workbench.tar"
        with tarfile.open(archive, "w", dereference=True) as tar:
            tar.add(source, arcname="original.tar.xz", recursive=False)
            for ds in dataset_rows(original / "runs.sqlite"):
                for k, path in ds["paths"].items():
                    old = Path(path)
                    if old.parent.parent == home / "datasets":
                        relative = old.relative_to(home)
                        actual = original / relative
                    else:
                        relative = Path("external") / ds["id"] / k / old.name
                        actual = old
                        if path not in mapping:
                            tar.add(actual, arcname=str(relative), recursive=False)
                    if file_hash(actual) != ds["hashes"][k]:
                        raise ValueError(f"Backup dataset dependency changed: {ds['id']} {k}")
                    mapping.setdefault(path, str(relative))
            data = json.dumps(mapping, sort_keys=True).encode()
            meta = tarfile.TarInfo("paths.json")
            meta.size = len(data)
            tar.addfile(meta, io.BytesIO(data))
        encrypted = scratch / "encrypted.gpg"
        gpg("encrypt", key, archive, encrypted)
        encrypted.rename(output)


def remap(value, mapping):
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [remap(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: remap(v, mapping) for k, v in value.items()}
    return value


def restore(source, key, destination):
    destination = destination.absolute()
    if destination.exists():
        raise ValueError("Restore into a new directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        archive = scratch / "decrypted.tar"
        gpg("decrypt", key, source, archive)
        bundle = scratch / "bundle"
        extract_files(archive, bundle)
        checkout = scratch / "checkout"
        extract_files(bundle / "original.tar.xz", checkout)
        if (bundle / "external").exists():
            (bundle / "external").rename(checkout / "external")
        entries = json.loads((bundle / "paths.json").read_text())
        if any(Path(v).is_absolute() or ".." in Path(v).parts for v in entries.values()):
            raise ValueError("Invalid restore path")
        mapping = {p: str(destination / rel) for p, rel in entries.items()}
        index = checkout / "runs.sqlite"
        versions = dataset_rows(index)
        files = 0
        for ds in versions:
            for k, path in ds["paths"].items():
                if file_hash(checkout / entries[path]) != ds["hashes"][k]:
                    raise ValueError(f"Restored file mismatch: {ds['id']} {k}")
                files += 1
        with closing(sqlite3.connect(index)) as db, db:
            for table in ("datasets", "eval_suites"):
                for ident, body in db.execute(f"SELECT id,payload FROM {table}").fetchall():
                    result = remap(json.loads(body), mapping)
                    db.execute(f"UPDATE {table} SET payload=? WHERE id=?", (json.dumps(result, ensure_ascii=False), ident))
        checkout.rename(destination)
    return {"dataset_versions": len(versions), "verified_files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("create")
    pack.add_argument("--original-home", type=Path, required=True)
    unpack = commands.add_parser("restore")
    for cmd in (pack, unpack):
        for name in ("source", "key", "output"):
            cmd.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "create":
        create(args.source, args.original_home, args.key, args.output)
    else:
        print(json.dumps(restore(args.source, args.key, args.output)))


if __name__ == "__main__":
    main()
