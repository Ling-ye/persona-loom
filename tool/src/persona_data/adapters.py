from __future__ import annotations

import io
import json
import re
from importlib.metadata import entry_points
from importlib.resources import files
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlparse
from xml.etree import ElementTree

import feedparser
import trafilatura
from bs4 import BeautifulSoup
from pypdf import PdfReader

from .http_client import Http
from .models import (
    AdapterError,
    DiscoveryPage,
    Document,
    RawDocument,
    Reference,
    Segment,
    Source,
    canonical,
)


def catalog():
    return json.loads(files("persona_data").joinpath("catalog.json").read_text(encoding="utf-8"))


def segments(text, attribution="unknown"):
    blocks = [x.strip() for x in re.split(r"\n\s*\n|\n", text) if x.strip()]
    result = []
    for block in blocks:
        # Keep source offsets instead of inventing a speaker for scraped paragraphs.
        for offset in range(0, len(block), 1600):
            result.append(Segment(text=block[offset:offset + 1600], attribution=attribution,
                                  locator=f"paragraph:{len(result)}"))
    return result


def allowed_url(url, source):
    p = urlparse(url)
    if p.scheme not in {"http", "https"}:
        return False
    host = (p.hostname or "").lower()
    platform = ("x" if host in {"x.com", "twitter.com", "www.x.com", "www.twitter.com"} else
                "youtube" if host in {"youtube.com", "www.youtube.com", "youtu.be"} else
                "mediawiki" if host.endswith(".wikipedia.org") else "web")
    if source.channel in {"web", "rss"} and platform != "web":
        return False
    if source.channel in {"x", "youtube"} and platform != source.channel:
        return False
    domains = source.allowed_domains or [
        urlparse(s).hostname for s in source.seeds if urlparse(s).hostname
    ]
    if source.channel == "x" and not domains:
        domains = ["x.com", "twitter.com"]
    if domains and not any(host == d or host.endswith("." + d) for d in domains):
        return False
    return not any(re.search(pat, url) for pat in source.exclude_patterns)


class ChannelAdapter(Protocol):
    api_version: int

    def describe(self) -> dict: ...
    def check(self, config: Source) -> dict: ...
    def discover(self, source: Source, cursor: dict | None) -> DiscoveryPage: ...
    def fetch(self, reference: Reference) -> RawDocument: ...
    def normalize(self, raw: RawDocument) -> list[Document]: ...


class Base:
    api_version = 1
    id = ""

    def __init__(self, http: Http, source: Source):
        self.http, self.source = http, source

    @classmethod
    def describe(cls):
        return next(c for c in catalog() if c["id"] == cls.id) | {
            "config_schema": Source.model_json_schema()
        }

    def check(self, config):
        return {"status": "configured", "live_verified": False}

    def fetch(self, reference):
        response = self.http.get(reference.url, allowed=lambda u: allowed_url(u, self.source))
        return RawDocument(reference=reference, data=response.content,
                           mime=response.headers.get("content-type", "").split(";")[0],
                           metadata={"final_url": str(response.url)})

    def normalize(self, raw):
        return [parse_document(raw, self.source)]


def parse_document(raw, source):
    url = raw.reference.url
    if raw.mime == "application/pdf" or urlparse(url).path.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw.data))
        parts = []
        for n, page in enumerate(reader.pages):
            for seg in segments(page.extract_text() or "", source.attribution):
                seg.locator = f"page:{n + 1}/{seg.locator}"
                parts.append(seg)
        text = "\n".join(x.text for x in parts)
        return Document(identity=canonical(url), url=url, title=Path(urlparse(url).path).name,
                        text=text, license=source.license, segments=parts)
    html = raw.data.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    for item in soup(["script", "style", "nav", "footer", "header"]):
        item.decompose()
    text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    if not text:
        root = soup.find("article") or soup.find("main")
        text = root.get_text("\n", strip=True) if root else ""
    meta = trafilatura.extract_metadata(html, default_url=url)
    lang = soup.html.get("lang", "unknown") if soup.html else "unknown"
    return Document(
        identity=canonical(url), url=url, title=(meta.title if meta else None) or "",
        text=text, language=lang, author=meta.author if meta else None,
        published_at=meta.date if meta else None, license=source.license,
        segments=segments(text, source.attribution),
    )


class WebPublic(Base):
    id = "web_public"

    def discover(self, source, cursor=None):
        state = cursor or {"queue": [[u, 0] for u in source.seeds], "seen": []}
        queue, seen = list(state["queue"]), set(state["seen"])
        items = []
        while queue and len(items) < 8 and len(seen) < source.max_items * 3:
            url, depth = queue.pop(0)
            key = canonical(url)
            if key in seen or not allowed_url(url, source):
                continue
            seen.add(key)
            sitemap = urlparse(url).path.endswith((".xml", ".xml.gz"))
            if not sitemap:
                items.append(Reference(url=url, metadata={"depth": depth}))
            if depth >= source.max_depth and not sitemap:
                continue
            try:
                response = self.http.get(url, allowed=lambda u: allowed_url(u, source))
                if sitemap:
                    root = ElementTree.fromstring(response.content)
                    links = [el.text for el in root.iter() if el.tag.endswith("loc") and el.text]
                elif "html" in response.headers.get("content-type", ""):
                    soup = BeautifulSoup(response.content, "html.parser")
                    links = [urljoin(url, a["href"]) for a in soup.select("a[href]")]
                else:
                    links = []
                for link in links:
                    if allowed_url(link, source) and canonical(link) not in seen:
                        if source.include_patterns and not any(re.search(p, unquote(link)) for p in source.include_patterns):
                            continue
                        if re.search(r"\.(jpg|png|gif|zip|mp3|mp4|css|js)(\?|$)", link, re.IGNORECASE):
                            continue
                        queue.append([link, depth + 1])
                queue = queue[:source.max_items * 4]
            except (AdapterError, ElementTree.ParseError):
                # The same reference is still fetched by the engine, which records its error.
                pass
        return DiscoveryPage(items=items, cursor={"queue": queue, "seen": sorted(seen)} if queue else None)


class MediaWiki(Base):
    id = "mediawiki_api"

    def check(self, config):
        if not config.api_url:
            return {"status": "missing_config", "message": "api_url is required", "live_verified": False}
        return super().check(config)

    def _query(self, **params):
        url = self.source.api_url + "?" + urlencode({"format": "json", "formatversion": 2, **params})
        response = self.http.get(url, robots=False,
                                 allowed=lambda u: urlparse(u).hostname == urlparse(self.source.api_url).hostname)
        data = response.json()
        if "error" in data:
            raise AdapterError("api_error", str(data["error"]))
        return data

    def discover(self, source, cursor=None):
        state = cursor or {"query": 0, "offset": 0, "seeded": False}
        refs = []
        if not state["seeded"]:
            for seed in source.seeds:
                title = unquote(urlparse(seed).path.split("/wiki/")[-1]) if "://" in seed else seed
                refs.append(Reference(url=seed if "://" in seed else source.api_url.rsplit("/w/", 1)[0] + "/wiki/" + title,
                                      metadata={"title": title}))
            state["seeded"] = True
        q = state["query"]
        if q < len(source.queries):
            data = self._query(action="query", list="search", srsearch=source.queries[q],
                               srlimit=20, sroffset=state["offset"])
            for item in data.get("query", {}).get("search", []):
                refs.append(Reference(url=source.api_url.rsplit("/w/", 1)[0] + "/wiki/" + item["title"],
                                      metadata={"title": item["title"]}))
            if "continue" in data:
                state["offset"] = data["continue"]["sroffset"]
            else:
                state["query"], state["offset"] = q + 1, 0
        return DiscoveryPage(items=refs, cursor=state if state["query"] < len(source.queries) else None)

    def fetch(self, reference):
        title = reference.metadata.get("title") or unquote(urlparse(reference.url).path.split("/wiki/")[-1])
        data = self._query(action="query", prop="revisions|info", rvprop="ids|timestamp|content",
                           rvslots="main", inprop="url", titles=title, redirects=1)
        page = data.get("query", {}).get("pages", [{}])[0]
        if page.get("missing"):
            raise AdapterError("not_found", "Wiki page is missing")
        revision = page.get("revisions", [{}])[0]
        parsed = self._query(action="parse", oldid=revision.get("revid"), prop="text|externallinks")
        return RawDocument(reference=reference, data=json.dumps({"page": page, "parse": parsed.get("parse", {})},
                           ensure_ascii=False).encode(), mime="application/json")

    def normalize(self, raw):
        payload = json.loads(raw.data)
        page, parsed = payload["page"], payload["parse"]
        soup = BeautifulSoup(parsed.get("text", ""), "html.parser")
        for tag in soup.select(".mw-editsection, .navbox, .reflist, .reference"):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
        rev = page.get("revisions", [{}])[0]
        return [Document(identity=f"mediawiki:{urlparse(self.source.api_url).hostname}:{page['pageid']}",
                         url=page.get("fullurl", raw.reference.url), title=page["title"], text=text,
                         language=urlparse(self.source.api_url).hostname.split(".")[0],
                         revision=str(rev.get("revid")), license=self.source.license,
                         segments=segments(text, "third_party"),
                         metadata={"revision_timestamp": rev.get("timestamp"),
                                   "references": parsed.get("externallinks", [])})]


class Feed(Base):
    id = "feed"

    def discover(self, source, cursor=None):
        index = (cursor or {}).get("index", 0)
        if index >= len(source.seeds):
            return DiscoveryPage(items=[])
        response = self.http.get(source.seeds[index])
        parsed = feedparser.parse(response.content)
        refs = [Reference(url=e.link, metadata={"feed_id": e.get("id"), "published_at": e.get("published")})
                for e in parsed.entries if e.get("link") and allowed_url(e.link, source)]
        return DiscoveryPage(items=refs, cursor={"index": index + 1} if index + 1 < len(source.seeds) else None)


class YouTube(Base):
    id = "youtube_transcript"

    def discover(self, source, cursor=None):
        index = (cursor or {}).get("index", 0)
        if index >= len(source.seeds):
            return DiscoveryPage(items=[])
        url = source.seeds[index]
        if "/feeds/" in url:
            response = self.http.get(url)
            parsed = feedparser.parse(response.content)
            refs = [Reference(url=e.link, metadata={"title": e.get("title"), "author": e.get("author")})
                    for e in parsed.entries if e.get("link")]
        else:
            refs = [Reference(url=url)]
        return DiscoveryPage(items=refs, cursor={"index": index + 1} if index + 1 < len(source.seeds) else None)

    def fetch(self, reference):
        from youtube_transcript_api import YouTubeTranscriptApi

        url = canonical(reference.url)
        video_id = parse_qs(urlparse(url).query).get("v", [None])[0]
        if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            raise AdapterError("unsupported", "Supply a video URL or channel RSS feed, not a channel handle")
        try:
            metadata_url = "https://www.youtube.com/oembed?" + urlencode({"url": url, "format": "json"})
            metadata = self.http.get(metadata_url, robots=False,
                                     allowed=lambda u: urlparse(u).hostname == "www.youtube.com").json()
            title = metadata.get("title", "")
            if re.search(r"MEMBERSHIP|メンバー限定|オリジナルMV|covered|歌ってみた|XFD|Trailer", title, re.IGNORECASE):
                raise AdapterError("content_excluded", "Membership, lyrics, and music-only videos are excluded")
            authors = self.source.options.get("allowed_author_urls", [])
            if authors and metadata.get("author_url", "").rstrip("/") not in [a.rstrip("/") for a in authors]:
                raise AdapterError("wrong_author", "Video uploader does not match selected official channels")
            transcripts = list(YouTubeTranscriptApi().list(video_id))
            candidates = [t for t in transcripts if t.language_code.split("-")[0] in self.source.languages]
            candidates.sort(key=lambda t: (t.is_generated, self.source.languages.index(t.language_code.split("-")[0])))
            if not candidates:
                raise AdapterError("no_transcript", "No transcript in selected languages")
            transcript = candidates[0]
            fetched = transcript.fetch()
            data = {"video_id": video_id, "language": transcript.language_code,
                    "is_generated": transcript.is_generated, "snippets": fetched.to_raw_data(),
                    "video_metadata": metadata}
            return RawDocument(reference=reference, data=json.dumps(data, ensure_ascii=False).encode(),
                               mime="application/json")
        except AdapterError:
            raise
        except Exception as exc:
            name = type(exc).__name__
            code = ("blocked" if name in {"RequestBlocked", "IpBlocked", "PoTokenRequired"} else
                    "not_found" if name == "VideoUnavailable" else
                    "no_transcript" if name in {"TranscriptsDisabled", "NoTranscriptFound"} else "remote_error")
            raise AdapterError(code, f"{name}: {str(exc)[:500]}") from exc

    def normalize(self, raw):
        data = json.loads(raw.data)
        parts = [Segment(text=x["text"], start=x["start"], duration=x["duration"],
                         attribution=self.source.attribution,
                         speaker=self.source.account if self.source.attribution == "first_person" else None)
                 for x in data["snippets"]]
        return [Document(identity="youtube:" + data["video_id"], url=canonical(raw.reference.url),
                         title=data.get("video_metadata", {}).get("title") or raw.reference.metadata.get("title") or data["video_id"],
                         text="\n".join(x.text for x in parts), language=data["language"],
                         author=data.get("video_metadata", {}).get("author_name") or raw.reference.metadata.get("author"), segments=parts,
                         group_key="youtube:" + data["video_id"],
                         metadata={"auto_captions": data["is_generated"], **data.get("video_metadata", {})})]


class XPublic(Base):
    id = "x_public"

    def discover(self, source, cursor=None):
        return DiscoveryPage(items=[Reference(url=u) for u in source.seeds])

    def normalize(self, raw):
        soup = BeautifulSoup(raw.data, "html.parser")
        posts = []
        for tag in soup.select('script[type="application/ld+json"]'):
            try:
                data = json.loads(tag.string or tag.get_text())
                nodes = data if isinstance(data, list) else [data]
                for node in nodes:
                    if isinstance(node, dict):
                        posts.extend(node.get("@graph", [node]))
            except (ValueError, TypeError):
                continue
        post = next((p for p in posts if isinstance(p, dict) and p.get("@type") == "SocialMediaPosting"
                     and p.get("articleBody")), None)
        if not post:
            raise AdapterError("unavailable", "No complete public post body; login walls and snippets are not data")
        author = post.get("author", {})
        author_url = author.get("url", "") if isinstance(author, dict) else ""
        expected = self.source.account
        handle = urlparse(author_url).path.strip("/").split("/")[0]
        if expected and handle.lower() != expected.lower():
            raise AdapterError("wrong_author", "Post author does not match configured account")
        text = post["articleBody"]
        return [Document(identity=canonical(raw.reference.url), url=raw.reference.url, text=text,
                         author=handle or None, published_at=post.get("datePublished"),
                         language=post.get("inLanguage", "unknown"),
                         segments=segments(text, "first_person" if expected else "unknown"))]


def parse_subtitles(text, attribution):
    parts = []
    pattern = re.compile(r"(?m)^(\d{1,2}:)?(\d{2}):(\d{2}[.,]\d{3})\s+-->\s+"
                         r"(\d{1,2}:)?(\d{2}):(\d{2}[.,]\d{3})[^\n]*\n")
    matches = list(pattern.finditer(text))
    for i, match in enumerate(matches):
        start = int((match[1] or "0:")[:-1]) * 3600 + int(match[2]) * 60 + float(match[3].replace(",", "."))
        end = int((match[4] or "0:")[:-1]) * 3600 + int(match[5]) * 60 + float(match[6].replace(",", "."))
        body = text[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        body = re.sub(r"\n\s*\d+\s*$", "", body).strip()
        body = BeautifulSoup(body, "html.parser").get_text()
        if body:
            parts.append(Segment(text=body, start=start, duration=max(0, end - start), attribution=attribution))
    return parts


class LocalImport(Base):
    id = "local_import"

    def check(self, config):
        missing = [s for s in config.seeds if not Path(s).is_file()]
        return {"status": "missing_config" if missing else "configured",
                "missing": missing, "live_verified": False}

    def discover(self, source, cursor=None):
        offset = (cursor or {}).get("offset", 0)
        batch = source.seeds[offset:offset + 20]
        return DiscoveryPage(items=[Reference(url=Path(s).resolve().as_uri()) for s in batch],
                             cursor={"offset": offset + 20} if offset + 20 < len(source.seeds) else None)

    def fetch(self, reference):
        path = Path(unquote(urlparse(reference.url).path))
        allowed = {Path(p).resolve() for p in self.source.seeds}
        if path.resolve() not in allowed:
            raise AdapterError("outside_source", "File is not explicitly selected")
        if path.stat().st_size > self.http.max_bytes:
            raise AdapterError("too_large", "Local file exceeds byte limit")
        return RawDocument(reference=reference, data=path.read_bytes(),
                           mime="application/pdf" if path.suffix.lower() == ".pdf" else "text/plain")

    def normalize(self, raw):
        path = Path(unquote(urlparse(raw.reference.url).path))
        if path.suffix.lower() == ".pdf":
            return [parse_document(raw, self.source)]
        text = raw.data.decode("utf-8-sig")
        if path.suffix.lower() == ".jsonl":
            result = []
            for index, line in enumerate(text.splitlines()):
                if not line.strip():
                    continue
                item = json.loads(line)
                item.setdefault("url", raw.reference.url + f"#row={index}")
                item.setdefault("identity", canonical(item["url"]) if "url" in json.loads(line)
                                else raw.reference.url + f"#row={index}")
                doc = Document.model_validate(item)
                if not doc.segments:
                    doc.segments = segments(doc.text, self.source.attribution)
                result.append(doc)
            return result
        parts = parse_subtitles(text, self.source.attribution) if path.suffix.lower() in {".vtt", ".srt"} else segments(text, self.source.attribution)
        return [Document(identity=raw.reference.url, url=raw.reference.url, title=path.name,
                         text="\n".join(s.text for s in parts), segments=parts,
                         license=self.source.license)]


BUILTINS = {cls.id: cls for cls in (WebPublic, MediaWiki, Feed, YouTube, XPublic, LocalImport)}


def registry():
    result = dict(BUILTINS)
    for entry in entry_points(group="persona_data.adapters"):
        if entry.name in result:
            raise ValueError(f"Adapter name collision: {entry.name}")
        cls = entry.load()
        if getattr(cls, "api_version", None) != 1:
            raise ValueError(f"Unsupported adapter API version: {entry.name}")
        result[entry.name] = cls
    return result


def make_adapter(source, http):
    cls = registry().get(source.adapter)
    if not cls:
        raise AdapterError("unsupported", f"Adapter {source.adapter} is not implemented")
    adapter = cls(http, source)
    if adapter.describe()["channel"] != source.channel:
        raise AdapterError("invalid_config", "Adapter and source channel disagree")
    return adapter
