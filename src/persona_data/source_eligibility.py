"""Apply current source policy to old memberships without changing archived versions.

Eligibility is a document/usage gate, not a replacement for claim-level attribution.
Mixed interviews may be examined for style, but the evidence extractor must still
verify each quoted speaker. Explicit user lyric resources use a separate purpose.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

from .adapters import allowed_url
from .models import Document, Source

POLICY_VERSION = 1
_ADMIN_PATH = re.compile(
    r"(?:^|/)(?:signin|sign-in|signup|sign-up|login|logout|register|registration|dashboard|"
    r"password-reset|reset-password|privacy|terms|faq|help)(?:/|$)|"
    r"^/about/(?:account|payment|law|privacy|terms|environment|customer_harassment)(?:/|$)", re.I
)
_ADMIN_TITLE = re.compile(
    r"利用規約|プライバシー|よくあるご質問|特定商取引|推奨環境|お支払い|アカウントについて|"
    r"^(?:ログイン|新規アカウント登録|sign[ -]?in|log[ -]?in|sign[ -]?up|privacy policy|"
    r"terms (?:of service|and conditions)|注册|登录|隐私政策|用户协议)(?:$|\s|[|｜])", re.I
)
_INDEX_TITLE = re.compile(
    r"^(?:news|discography|live/event|schedule|gallery|wallpaper|video|movie)(?:\s*[|｜].*)?$", re.I
)
_INDEX_PATH = re.compile(
    r"^/(?:news|events?|discography)/?$|^/news/page/\d+/?$|"
    r"^/contents/(?:news|schedule)/?$|^/movies/categories/[^/]+/?$|"
    r"^/group/(?:gallery|wallpaper)/?$", re.I
)
_METADATA_KINDS = {"feed", "rss", "atom", "index", "listing", "catalog", "catalogue", "navigation"}
_FACT_ONLY_KINDS = {"credits", "discography", "official_profile", "press_release", "lyrics"}


@dataclass(frozen=True)
class Eligibility:
    allowed: bool
    allowed_usages: tuple[str, ...]
    reasons: tuple[str, ...] = ()
    usage_reasons: tuple[str, ...] = ()


def _deny(reason: str) -> Eligibility:
    return Eligibility(False, (), (reason,))


def assess_document(source: Source, document: Document | Mapping[str, Any]) -> Eligibility:
    """Return explainable current eligibility; never mutate source/document or query a network."""
    doc = document.model_dump() if isinstance(document, Document) else document
    metadata = doc.get("metadata") or {}
    if not source.enabled:
        return _deny("source_disabled")
    if source.options.get("metadata_only") or metadata.get("metadata_only"):
        return _deny("metadata_only")
    content_kind = str(metadata.get("content_type", metadata.get("document_kind", ""))).lower()
    if content_kind in _METADATA_KINDS or metadata.get("is_index"):
        return _deny("index_or_feed_document")
    if metadata.get("is_advertisement"):
        return _deny("advertisement")
    # The lyric importer intentionally keeps usages=[] to prevent biography/style extraction.
    lyric_resource = (source.channel == "local" and source.options.get("content_type") == "lyrics"
                      and content_kind == "lyrics" and metadata.get("input_origin") == "user_supplied_file")
    if not source.usages and not lyric_resource:
        return _deny("no_allowed_usages")
    if content_kind == "lyrics" and not lyric_resource:
        return _deny("lyrics_not_persona_evidence")
    if source.attribution == "fiction":
        return _deny("fiction_excluded")
    url = str(doc.get("url") or "")
    parsed = urlparse(url)
    decoded_url = unquote(url)
    if source.channel != "local":
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return _deny("invalid_public_url")
    domains = source.allowed_domains or ([] if source.channel == "local" else
                                         [urlparse(s).hostname for s in source.seeds if urlparse(s).hostname])
    if domains:
        host = (parsed.hostname or "").lower().rstrip(".")
        if not any(host == d.lower().rstrip(".") or host.endswith("." + d.lower().rstrip("."))
                   for d in domains):
            return _deny("outside_allowed_domains")
    if any(re.search(pat, decoded_url) for pat in source.exclude_patterns):
        return _deny("excluded_url_pattern")
    if source.include_patterns and not any(re.search(pat, decoded_url) for pat in source.include_patterns):
        return _deny("missing_included_url_pattern")
    if source.channel != "local" and not allowed_url(url, source):
        return _deny("outside_selected_channel")
    title = str(doc.get("title") or "").strip()
    if ((parsed.scheme in {"http", "https"} and _ADMIN_PATH.search(unquote(parsed.path)))
            or _ADMIN_TITLE.search(title)):
        return _deny("administrative_page")
    if not lyric_resource and (_INDEX_TITLE.fullmatch(title) or "画像一覧" in title
                               or _INDEX_PATH.search(unquote(parsed.path))):
        return _deny("index_or_listing_page")
    # A feed adapter imports linked article bodies, never the feed envelope as evidence.
    if source.adapter == "feed" and url in source.seeds:
        return _deny("feed_envelope")
    text = str(doc.get("text") or "").strip()
    minimum = int(source.options.get("minimum_body_chars", 1 if lyric_resource or source.attribution == "first_person" or doc.get("segments") else 40))
    if not text or not any(ch.isalnum() for ch in text) or len(text) < max(1, minimum):
        return _deny("empty_or_short_body")
    if re.search(r"<(?:!doctype\s+html|html|head|script)\b", text, re.I):
        return _deny("unparsed_html")
    if source.since or source.until:
        try:
            date = datetime.fromisoformat(str(doc.get("published_at") or "").replace("Z", "+00:00")).date()
            if source.since and date < datetime.fromisoformat(source.since).date():
                return _deny("before_range")
            if source.until and date > datetime.fromisoformat(source.until).date():
                return _deny("after_range")
        except ValueError:
            return _deny("date_unknown")
    language = str(doc.get("language") or "unknown").split("-")[0]
    if language != "unknown" and source.languages and language not in {x.split("-")[0] for x in source.languages}:
        return _deny("language_excluded")
    if source.channel == "x" and source.account and doc.get("author") != source.account:
        return _deny("wrong_author")
    if source.channel == "youtube" and source.options.get("allowed_author_urls"):
        if metadata.get("author_url") not in source.options["allowed_author_urls"]:
            return _deny("unknown_or_wrong_uploader")
    if lyric_resource:
        return Eligibility(True, ("lyrics",))
    usages = set(source.usages)
    usage_reasons = []
    # Official credit pages can be factual even when a broad source was configured mixed.
    fact_only = (content_kind in _FACT_ONLY_KINDS or "/discography/" in parsed.path
                 or metadata.get("attribution") in {"staff", "third_party", "fiction"})
    if "style" in usages:
        if source.attribution not in {"first_person", "mixed"}:
            usages.remove("style")
            usage_reasons.append("style_requires_first_person_or_mixed_source")
        elif fact_only:
            usages.remove("style")
            usage_reasons.append("document_is_facts_only")
        elif metadata.get("auto_captions") and not metadata.get("speaker_reviewed"):
            usages.remove("style")
            usage_reasons.append("automatic_caption_speaker_unreviewed")
        elif metadata.get("speaker_attribution") == "unknown":
            usages.remove("style")
            usage_reasons.append("document_speaker_unknown")
    if not usages:
        return Eligibility(False, (), ("no_eligible_usage",), tuple(usage_reasons))
    return Eligibility(True, tuple(sorted(usages)), (), tuple(usage_reasons))
