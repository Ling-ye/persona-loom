"""Original offline fixtures for source-policy changes and historical reproducibility."""
import json

import pytest

from persona_data.build import EvidenceBatch, export, prepare_evidence
from persona_data.models import Character, Config, Document, RawDocument, Reference, Source
from persona_data.source_eligibility import assess_document
from persona_data.store import Store

BODY = "星灯正在介绍自己的原创插画作品，并解释如何观察色彩、逐步练习和保持好奇。" * 2


def source(**changes):
    fields = dict(id="articles", channel="web", adapter="web_public", attribution="mixed",
                  usages=["facts", "style"], allowed_domains=["example.org"])
    return Source(**(fields | changes))


def document(**changes):
    fields = dict(identity="article:1", url="https://example.org/interviews/one", title="星灯访谈",
                  text=BODY, language="zh", published_at="2024-06-01")
    return Document(**(fields | changes))


def config(tmp_path, sources):
    return Config(character=Character(id="star", name="星灯"), sources=sources,
                  workspace=str(tmp_path / "workspace"))


def save(store, cfg, src, doc):
    return store.save_document(cfg.character.id, src, doc,
                               RawDocument(reference=Reference(url=doc.url), data=doc.text.encode(), mime="text/plain"))


@pytest.mark.parametrize("changes,reason", [
    ({"enabled": False}, "source_disabled"),
    ({"usages": []}, "no_allowed_usages"),
    ({"options": {"metadata_only": True}}, "metadata_only"),
    ({"allowed_domains": ["other.example"]}, "outside_allowed_domains"),
    ({"include_patterns": [r"/announcements/"]}, "missing_included_url_pattern"),
    ({"exclude_patterns": [r"/interviews/"]}, "excluded_url_pattern"),
    ({"attribution": "fiction"}, "fiction_excluded"),
    ({"since": "2025-01-01"}, "before_range"),
    ({"until": "2023-12-31"}, "after_range"),
    ({"languages": ["ja"]}, "language_excluded"),
])
def test_source_policy_reasons(changes, reason):
    result = assess_document(source(**changes), document())
    assert not result.allowed and reason in result.reasons


@pytest.mark.parametrize("path", ["/signin", "/signup", "/dashboard/subscriptions", "/about/payment", "/help"])
def test_administrative_paths_are_excluded_even_with_artist_name(path):
    result = assess_document(source(), document(url="https://example.org" + path))
    assert result.reasons == ("administrative_page",)


@pytest.mark.parametrize("changes,reason", [
    ({"text": "  \n "}, "empty_or_short_body"),
    ({"text": "<html><body>" + BODY + "</body></html>"}, "unparsed_html"),
    ({"metadata": {"metadata_only": True}}, "metadata_only"),
    ({"metadata": {"content_type": "feed"}}, "index_or_feed_document"),
    ({"metadata": {"is_advertisement": True}}, "advertisement"),
    ({"title": "NEWS｜星灯"}, "index_or_listing_page"),
    ({"title": "星灯访谈の画像一覧 - Example"}, "index_or_listing_page"),
    ({"metadata": {"content_type": "lyrics"}}, "lyrics_not_persona_evidence"),
])
def test_body_and_document_kind_gate(changes, reason):
    assert assess_document(source(), document(**changes)).reasons == (reason,)


def test_domain_boundary_and_percent_encoded_filter():
    assert assess_document(source(), document(url="https://example.org.evil.test/interviews/one")).reasons == ("outside_allowed_domains",)
    assert assess_document(source(), document(url="https://sub.example.org/interviews/one")).allowed
    result = assess_document(source(exclude_patterns=[r"/private/"]),
                             document(url="https://example.org/%70rivate/one"))
    assert result.reasons == ("excluded_url_pattern",)


def test_credit_page_is_fact_only_even_under_mixed_source():
    result = assess_document(source(), document(url="https://example.org/discography/star/1/"))
    assert result.allowed_usages == ("facts",)
    assert result.usage_reasons == ("document_is_facts_only",)


def test_unknown_speaker_never_grants_style_and_caption_requires_review():
    assert assess_document(source(attribution="unknown"), document()).allowed_usages == ("facts",)
    assert assess_document(source(attribution="staff", usages=["style"]), document()).reasons == ("no_eligible_usage",)
    assert assess_document(source(), document(metadata={"auto_captions": True})).allowed_usages == ("facts",)
    assert assess_document(source(), document(metadata={"auto_captions": True, "speaker_reviewed": True})).allowed_usages == ("facts", "style")
    assert assess_document(source(), document(metadata={"speaker_attribution": "unknown"})).allowed_usages == ("facts",)


def test_feed_envelope_is_not_evidence_but_linked_body_is():
    src = source(channel="rss", adapter="feed", seeds=["https://example.org/feed"])
    assert assess_document(src, document(url=src.seeds[0])).reasons == ("feed_envelope",)
    assert assess_document(src, document()).allowed


def test_explicit_lyric_resource_has_separate_usage_and_cannot_be_biography(tmp_path):
    src = source(channel="local", adapter="local_import", allowed_domains=[], usages=[],
                 options={"content_type": "lyrics"})
    doc = document(url="file:///tmp/original.txt", text="窓のランプが朝を待っている", metadata={
        "content_type": "lyrics", "input_origin": "user_supplied_file"})
    cfg = config(tmp_path, [src])
    store = Store(cfg.workspace)
    try:
        save(store, cfg, src.id, doc)
        assert store.selected_documents(cfg)[0]["allowed_usages"] == ["lyrics"]
        assert store.selected_documents(cfg, purpose="evidence") == []
        assert len(store.selected_documents(cfg, purpose="lyrics")) == 1
    finally:
        store.close()


def test_current_config_cannot_be_bypassed_by_stale_selected_source(tmp_path):
    src = source()
    cfg = config(tmp_path, [src])
    store = Store(cfg.workspace)
    try:
        version = save(store, cfg, src.id, document())
        stale = src.model_copy(deep=True)
        src.enabled = False
        assert store.selected_documents(cfg, [stale]) == []
        assert store.selection_report["rejected"][0]["reasons"] == ["source_disabled"]
        assert store.db.execute("select id from versions").fetchone()[0] == version
    finally:
        store.close()


def test_excluded_membership_cannot_grant_style_to_same_version(tmp_path):
    official = source(id="official", attribution="staff")
    interview = source(id="interview", include_patterns=["/not-this/"])
    cfg = config(tmp_path, [official, interview])
    store = Store(cfg.workspace)
    try:
        doc = document()
        save(store, cfg, official.id, doc)
        save(store, cfg, interview.id, doc)
        selected = store.selected_documents(cfg, purpose="evidence")
        assert len(selected) == 1
        assert selected[0]["source_ids"] == ["official"]
        assert selected[0]["allowed_usages"] == ["facts"]
        assert selected[0]["allowed_usages_by_source"] == {"official": ["facts"]}
    finally:
        store.close()


def test_evidence_extraction_and_cache_respect_document_usage(tmp_path):
    src = source()
    cfg = config(tmp_path, [src])
    store = Store(cfg.workspace)
    try:
        version = save(store, cfg, src.id, document(url="https://example.org/discography/star/1/"))
        store.put_evidence("star", version, {"kind": "style", "quote": BODY, "speaker": "星灯",
                                            "attribution": "first_person", "confidence": 5})
        docs = store.selected_documents(cfg, purpose="evidence")
        class Teacher:
            def generate(self, prompt, schema):
                payload = json.loads(prompt[prompt.index('{"character"'):])
                assert payload["documents"][0]["usages"] == ["facts"]
                return EvidenceBatch.model_validate({"items": [dict(version_id=version, kind=kind,
                    quote=BODY, meaning="原创画作事实", speaker="星灯", attribution="first_person", confidence=5)
                    for kind in ["facts", "style"]]})
        assert [e["kind"] for e in prepare_evidence(cfg, store, docs, Teacher())] == ["facts"]
        assert [e["kind"] for e in prepare_evidence(cfg, store, docs, Teacher())] == ["facts"]
        assert len(store.evidence_for("star", [version])) == 2  # History remains intact.
    finally:
        store.close()


def test_new_filter_does_not_change_historical_export(tmp_path):
    src = source()
    cfg = config(tmp_path, [src])
    store = Store(cfg.workspace)
    try:
        version = save(store, cfg, src.id, document(url="https://example.org/signin"))
        old_snapshot = {"sources": [src.model_dump()], "versions": [version], "evidence_ids": []}
        store.save_build("old-build", "star", old_snapshot, 1, status="completed",
                         profile={"style_guide": ["原创测试表达。"], "evidence_ids": []})
        candidate = {"category": "daily", "scenario": "历史原创测试", "evidence_ids": [],
                     "messages": [{"role": "user", "content": "画好了吗？"},
                                  {"role": "assistant", "content": "还差一点，轮廓已经画好了。"}]}
        store.save_sample("old-build", "train", candidate, {"accepted": True}, True, 30)
        export(cfg, store, "old-build")
        path = store.root / "exports/old-build/train.jsonl"
        before = path.read_bytes()
        assert store.selected_documents(cfg, purpose="evidence") == []
        export(cfg, store, "old-build")
        assert path.read_bytes() == before
        assert store.build("old-build")["snapshot"] == old_snapshot
        assert store.db.execute("select count(*) from versions").fetchone()[0] == 1
    finally:
        store.close()
