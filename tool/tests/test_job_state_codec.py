import base64
import json
import sqlite3
import zlib
from pathlib import Path

import pytest
from test_dataset_v2 import fixture_config, seed_corpus

from persona_data.models import digest
from persona_data.snapshot import publish_snapshot
from persona_data.store import Store, decode_job_state, encode_job_state


def large_state():
    return {"build_id": "history", "offset": 0, "split": "train", "plan": {"prompt": "公开来源と歌詞。" * 15000},
            "reviews": [{"accepted": True, "score": 4}]}


def test_legacy_and_packed_state_are_lossless_and_checked():
    state = large_state()
    encoded = encode_job_state(state)
    assert len(encoded) < len(json.dumps(state, ensure_ascii=False)) / 10
    assert decode_job_state(encoded) == state
    assert decode_job_state(json.dumps(state, ensure_ascii=False)) == state
    assert decode_job_state(encode_job_state({"offset": 3})) == {"offset": 3}
    envelope = json.loads(encoded)
    envelope["payload"] = base64.b64encode(zlib.compress(b"{}")).decode()
    with pytest.raises(ValueError, match="checksum"):
        decode_job_state(json.dumps(envelope))


def test_packed_jobs_resume_and_snapshot_keeps_historical_state(tmp_path):
    cfg = fixture_config(tmp_path)
    store = seed_corpus(cfg)
    state = large_state()
    key = digest("packed fixture")
    store.save_job(cfg.character.id, "generation_batch", key, state, job_id=key)
    assert store.job(cfg.character.id, "generation_batch", key)["state"] == state
    assert store.generation_jobs(cfg.character.id, "history")[0]["state"] == state
    # Also retain a legacy uncompressed historical job through publication.
    legacy_key = digest("legacy fixture")
    legacy = json.dumps(state, ensure_ascii=False)
    with store.db:
        store.db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?)",
                         (legacy_key, cfg.character.id, "dataset_batch_v2", legacy_key,
                          "completed", legacy, "2026-01-01"))
    docs = Path(cfg.workspace) / "songs"
    docs.mkdir()
    (docs / "README.md").write_text("Preserve original repertoire documentation.")
    store.close()
    destination = tmp_path / "publication"
    publish_snapshot(cfg, destination)
    assert (destination / "songs/README.md").read_text() == "Preserve original repertoire documentation."
    database = destination / (cfg.character.id + ".sqlite")
    with sqlite3.connect(database) as frozen:
        assert frozen.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = frozen.execute("SELECT state FROM jobs").fetchall()
        assert all(decode_job_state(row[0]) == state for row in rows)
        assert all(len(row[0]) < len(legacy) / 10 for row in rows)
    # Restoring the self-contained SQLite file must keep normal Store APIs usable.
    restored = tmp_path / "restored"
    restored.mkdir()
    (restored / "corpus.sqlite").write_bytes(database.read_bytes())
    store = Store(restored)
    try:
        assert store.job(cfg.character.id, "dataset_batch_v2", legacy_key)["state"] == state
        assert store.generation_jobs(cfg.character.id, "history")[0]["state"] == state
    finally:
        store.close()
