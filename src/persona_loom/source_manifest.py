"""Import local snapshots with original URLs, verified hashes and bounded extraction windows."""

from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from persona_data.loom.store import file_hash, write_json
from persona_data.models import canonical, digest

from .contracts import Strict
from .media_review import MediaFiles, bind_snapshot


class Excerpt(Strict):
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def checked(self):
        if not 0 < self.end - self.start <= 5000:
            raise ValueError("每段提取窗口需要 1–5000 个原文字符。")
        return self


class Snapshot(Strict):
    url: str
    title: str = Field(min_length=1)
    text_file: str
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split: Literal["train", "validation", "test"]
    windows: list[Excerpt] = Field(min_length=1)
    raw_file: str | None = None
    raw_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    published_at: str | None = None
    license: str | None = None
    media: MediaFiles | None = None

    @model_validator(mode="after")
    def checked(self):
        url = urlsplit(self.url)
        local_media = self.media and url.scheme == "file" and not url.netloc and url.path.startswith("/")
        if not local_media and (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password):
            raise ValueError("来源清单需要原文的公开 URL。")
        if bool(self.raw_file) != bool(self.raw_sha256):
            raise ValueError("原始下载文件与指纹必须配对。")
        return self


class SourceManifest(Strict):
    format: Literal["persona-sources/1"]
    documents: list[Snapshot] = Field(min_length=1)


def load_snapshots(path):
    return SourceManifest.model_validate_json(path.read_bytes()).documents


def verified_bytes(manifest, name, expected):
    parent = manifest.parent.resolve()
    path = (parent / name).resolve()
    if not path.is_relative_to(parent) or not path.is_file():
        raise ValueError("来源文件须位于清单目录内。")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"来源文件指纹不符：{name}")
    return data


def capture_snapshot(root, manifest, snap):
    """Freeze the complete text; windows only delimit teacher requests."""
    text_bytes = verified_bytes(manifest, snap.text_file, snap.text_sha256)
    text = text_bytes.decode("utf-8")
    if not text.strip() or "\r" in text or text.startswith("\ufeff"):
        raise ValueError("原文快照需为非空、无 BOM、LF 换行的 UTF-8 文本。")
    windows = sorted({(w.start, w.end) for w in snap.windows})
    if any(end > len(text) for _, end in windows):
        raise ValueError("提取窗口超出原文范围。")
    media = bind_snapshot(manifest, snap, text) if snap.media else {}
    url = canonical(snap.url)
    binding = ["local-snapshot", url]
    if snap.media:
        binding.append(snap.media.review.sha256)
    folder = root / "sources" / digest(binding)[:24]
    raw = verified_bytes(manifest, snap.raw_file, snap.raw_sha256) if snap.raw_file else text_bytes
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "document.txt"
    target.write_bytes(text_bytes)
    (folder / "original.raw").write_bytes(raw)
    doc = {
        "id": digest([url, snap.text_sha256])[:24], "url": snap.url, "title": snap.title,
        "text_file": str(target.relative_to(root)), "text_sha256": snap.text_sha256,
        "group": digest(" ".join(text.split())), "revision": snap.text_sha256,
        "published_at": snap.published_at, "license": snap.license, "local": True,
        "source_split": snap.split, "windows": [{"start": start, "end": end} for start, end in windows],
        "source_manifest": manifest.name, "source_manifest_sha256": file_hash(manifest),
        **media,
    }
    result = {"location": str(manifest), "raw_sha256": digest(raw), "documents": [doc]}
    write_json(folder / "capture.json", result)
    write_json(folder / "manifest-entry.json", snap)
    return result
