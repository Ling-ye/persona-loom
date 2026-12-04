"""Capture public Bilibili parts or local recordings into a content-verified media directory."""

import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import httpx
from pydantic import Field

from persona_data.loom.store import file_hash, write_json

from .contracts import Strict
from .download_rate import configured_rate, download_bytes, paced_chunks
from .worker_network import windows_worker_proxy

WINDOWS_CURL = Path("/mnt/c/Windows/System32/curl.exe")


class Asset(Strict):
    file: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    def resolve(self, directory):
        path = (directory / self.file).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or not path.is_file()
            or file_hash(path) != self.sha256
        ):
            raise ValueError(f"媒体文件缺失或指纹不符：{self.file}")
        return path


class Capture(Strict):
    url: str
    title: str = Field(min_length=1)
    uploader: str = ""
    audio: Asset
    video: Asset | None = None
    part_id: str = ""


def bilibili_part(url):
    p = urlsplit(url)
    match = re.fullmatch(r"/video/(BV[A-Za-z0-9]{10})/?", p.path)
    if (
        p.scheme not in {"http", "https"}
        or p.hostname not in {"www.bilibili.com", "bilibili.com", "m.bilibili.com"}
        or not match
    ):
        raise ValueError("请提供 B 站视频页或本地录播文件。")
    part = int(parse_qs(p.query).get("p", ["1"])[0])
    if part < 1:
        raise ValueError("分 P 序号必须大于零。")
    return match[1], part


def discover_clips(directory, speaker, focus, backend, *, client=None):
    """Keep candidate Bilibili parts and surface the publisher's metadata for speaker selection."""
    prompt = (
        f"查找 {speaker} 本人有声音的 B 站直播或视频切片，关注{focus}。"
        "优先带字幕、能看到主播如何回应观众的原视频页，给出具体 BV 视频链接。"
    )
    found = backend.discover(prompt)
    urls = []
    for url in found["urls"]:
        try:
            bvid, part = bilibili_part(url)
        except ValueError:
            continue
        url = f"https://www.bilibili.com/video/{bvid}/" + (f"?p={part}" if part > 1 else "")
        if url not in urls:
            urls.append(url)
    clips = []
    if client is not None:
        for url in urls:
            try:
                view, page = part_metadata(client, url)
                title = view["title"]
                part_title = page["part"]
                clips.append(
                    {
                        "url": url,
                        "title": title,
                        "part_title": part_title,
                        "duration": page.get("duration"),
                        "uploader": view.get("owner", {}).get("name", ""),
                        "speaker_mentioned_in_title": speaker.casefold()
                        in (title + " " + part_title).casefold(),
                    }
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                clips.append({"url": url, "metadata_error": str(exc)})
    path = Path(directory) / "clip-discovery.json"
    write_json(
        path,
        {
            "speaker": speaker,
            "focus": focus,
            "discovery_only": True,
            "urls": urls,
            "clips": clips,
            "search": found,
        },
    )
    return path


def windows_https_chunks(url, headers):
    """Read a public HTTPS resource through Windows when the WSL network is unavailable."""
    if not WINDOWS_CURL.is_file() or urlsplit(url).scheme != "https":
        raise ValueError("Windows HTTPS 采集需要 WSL 的系统 curl.exe 和 HTTPS 地址。")
    args = [str(WINDOWS_CURL), "--disable", "--fail", "--silent", "--location", "--proto", "=https",
            "--proto-redir", "=https", "--connect-timeout", "15", "--speed-time", "60", "--speed-limit", "1"]
    for name in ("Referer", "User-Agent"):
        args.extend(["--header", f"{name}: {headers[name]}"])
    with subprocess.Popen([*args, "--", str(url)], stdout=subprocess.PIPE) as process:
        try:
            chunks = iter(lambda: process.stdout.read(65536), b"")
            rate = configured_rate()
            yield from paced_chunks(chunks, rate) if rate else chunks
            if process.wait():
                raise ValueError(f"Windows HTTPS 下载未完成，curl 退出码 {process.returncode}。")
        finally:
            if process.poll() is None:
                process.kill()


def bilibili_chunks(client, url, headers):
    if client is None:
        yield from windows_https_chunks(str(url), headers)
        return
    with client.stream("GET", url, headers=headers) as response:
        response.raise_for_status()
        yield from download_bytes(response)


def bilibili_api(client, source, endpoint, params):
    url = httpx.URL("https://api.bilibili.com/x/" + endpoint, params=params)
    headers = {"Referer": source, "User-Agent": "Mozilla/5.0"}
    result = json.loads(b"".join(bilibili_chunks(client, url, headers)))
    if result.get("code") != 0:
        raise ValueError(f"B 站未返回公开媒体：{result.get('message')}")
    return result["data"]


def part_metadata(client, url):
    bvid, part = bilibili_part(url)
    view = bilibili_api(client, url, "web-interface/view", {"bvid": bvid})
    page = next((p for p in view["pages"] if p["page"] == part), None)
    if not page:
        raise ValueError("指定分 P 不存在。")
    return view, page


def fetch_bilibili(client, url, folder):
    bvid, part = bilibili_part(url)
    source = f"https://www.bilibili.com/video/{bvid}/" + (f"?p={part}" if part != 1 else "")
    view, page = part_metadata(client, source)
    headers = {"Referer": source, "User-Agent": "Mozilla/5.0"}
    dash = (
        bilibili_api(client, source, "player/playurl", {"bvid": bvid, "cid": page["cid"], "fnval": 16}).get(
            "dash"
        )
        or {}
    )

    def download(stream, name):
        path = folder / name
        urls = [
            stream.get("baseUrl") or stream.get("base_url"),
            *(stream.get("backupUrl") or stream.get("backup_url") or []),
        ]
        last = None
        for link in urls:
            if not link or urlsplit(link).scheme not in {"https", "http"}:
                continue
            try:
                with path.open("wb") as dest:
                    for chunk in bilibili_chunks(client, link, headers):
                        dest.write(chunk)
                if not path.stat().st_size:
                    raise ValueError("媒体轨为空。")
                return Asset(file=name, sha256=file_hash(path))
            except (httpx.HTTPError, ValueError) as exc:
                last = exc
        raise ValueError("无法完整下载该媒体轨。") from last

    if not dash.get("audio") or not dash.get("video"):
        raise ValueError("此视频没有可公开读取的音视频轨。")
    audio = min(dash["audio"], key=lambda r: r["bandwidth"])
    video = min(dash["video"], key=lambda r: (abs(r.get("height", 720) - 720), r["bandwidth"]))
    return Capture(
        url=source,
        title=view["title"] if part == 1 else view["title"] + " · " + page["part"],
        uploader=view.get("owner", {}).get("name", ""),
        part_id=str(page["cid"]),
        audio=download(audio, "audio.m4a"),
        video=download(video, "video.m4s"),
    )


def capture(input_value, output, *, source_url="", title="", windows_https=False):
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError("采集目标已存在。请复用已有 capture.json 或选择新的目录。")
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "capture"
        stage.mkdir()
        if input_value.startswith(("https://", "http://")):
            if windows_https:
                record = fetch_bilibili(None, input_value, stage)
            else:
                with windows_worker_proxy(), httpx.Client(timeout=45, follow_redirects=True) as client:
                    record = fetch_bilibili(client, input_value, stage)
        else:
            original = Path(input_value).expanduser().resolve(strict=True)
            import av

            with av.open(str(original)) as container:
                if not container.streams.audio:
                    raise ValueError("录制文件没有音轨。")
                has_video = bool(container.streams.video)
            name = "recording" + original.suffix
            shutil.copyfile(original, stage / name)
            asset = Asset(file=name, sha256=file_hash(stage / name))
            record = Capture(
                url=source_url or original.as_uri(),
                title=title or original.stem,
                audio=asset,
                video=asset if has_video else None,
            )
        write_json(stage / "capture.json", record)
        stage.rename(target)
    return target / "capture.json"
