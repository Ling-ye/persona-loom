"""Optionally pace bulk response reads against one bandwidth budget across local workers."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .contracts import default_home


def configured_rate():
    directory = default_home() / "settings"
    setting = os.environ.get("PERSONA_LOOM_DOWNLOAD_BPS")
    if setting is None:
        try:
            config = json.loads((directory / "download.local.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            config = {}
        setting = config.get("bytes_per_second", 0)
    rate = int(setting)
    if rate < 0:
        raise ValueError("下载字节率不能为负数。")
    return rate


def paced_chunks(chunks, rate):
    state = Path(os.environ.get("PERSONA_LOOM_DOWNLOAD_STATE", default_home() / "settings/download-rate.sqlite3"))
    state.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(state, timeout=30, isolation_level=None)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, next_ns INTEGER, total INTEGER)")
        conn.execute("INSERT OR IGNORE INTO budget VALUES (1,0,0)")
        # Bound read-ahead from each concurrent HTTP response. Each chunk gets a distinct time slot.
        for chunk in chunks:
            if not chunk:
                continue
            conn.execute("BEGIN IMMEDIATE")
            now = time.time_ns()
            previous = conn.execute("SELECT next_ns FROM budget WHERE id=1").fetchone()[0]
            until = max(previous, now) + (len(chunk) * 1_000_000_000 + rate - 1) // rate
            conn.execute("UPDATE budget SET next_ns=?,total=total+? WHERE id=1", (until, len(chunk)))
            conn.commit()
            delay = (until - time.time_ns()) / 1_000_000_000
            if delay > 0:
                time.sleep(delay)
            yield chunk
    finally:
        conn.close()


def download_bytes(response):
    rate = configured_rate()
    if not rate:
        yield from response.iter_bytes()
        return
    yield from paced_chunks(response.iter_bytes(chunk_size=min(65536, max(1, rate // 32))), rate)


class PacedStream(httpx.SyncByteStream):
    def __init__(self, stream, rate):
        self.stream = stream
        self.rate = rate

    def __iter__(self):
        yield from paced_chunks(self.stream, self.rate)

    def close(self):
        self.stream.close()


def model_snapshot(repo_id, revision, cache_dir):
    """Keep Hub caching and resume semantics while sharing the media download budget."""
    from huggingface_hub import snapshot_download

    if not configured_rate():
        return snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
    # Isolate the HTTP hook and disable the native transfer backend for this download.
    return subprocess.check_output(
        [sys.executable, "-m", __name__, repo_id, revision, str(cache_dir)],
        env={**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"}, text=True,
    ).strip()


def pace_hub_client(rate):
    from huggingface_hub import __version__

    if int(__version__.split(".")[0]) >= 1:
        from huggingface_hub import get_session

        def pace_response(response):
            if response.request.method == "GET" and not response.is_stream_consumed:
                response.stream = PacedStream(response.stream, rate)

        get_session().event_hooks["response"].append(pace_response)
    else:
        import requests
        from huggingface_hub import configure_http_backend

        def pace_legacy(response, **kwargs):
            if response.request.method == "GET":
                original = response.iter_content

                def receive(chunk_size=1, decode_unicode=False):
                    chunks = original(min(chunk_size or 65536, 65536), decode_unicode=decode_unicode)
                    yield from paced_chunks(chunks, rate)

                response.iter_content = receive

        def client():
            session = requests.Session()
            session.hooks["response"].append(pace_legacy)
            return session

        configure_http_backend(backend_factory=client)


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    from .worker_network import windows_worker_proxy

    with windows_worker_proxy():
        if rate := configured_rate():
            pace_hub_client(rate)
        repo_id, revision, cache_dir = sys.argv[1:]
        print(snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir))
