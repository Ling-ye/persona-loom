import gzip
import json
from pathlib import Path

import httpx
import pytest

from persona_data.adapters import (
    MediaWiki,
    XPublic,
    allowed_url,
    catalog,
    parse_subtitles,
    registry,
)
from persona_data.build import Profile, build, export
from persona_data.engine import collect
from persona_data.http_client import Http
from persona_data.models import (
    AdapterError,
    Candidate,
    CandidateBatch,
    Character,
    Config,
    Document,
    Generation,
    RawDocument,
    Reference,
    ReviewBatch,
    Source,
    canonical,
    digest,
)
from persona_data.quality import assign_splits, validate_candidate
from persona_data.store import Store


def config(tmp_path, sources=None, name="demo"):
    return Config(
        character=Character(id=name, name="星灯"),
        sources=sources or [Source(id="local", channel="local", adapter="local_import", attribution="first_person",
                                   usages=["facts", "style"])],
        workspace=str(tmp_path / "workspace"), request_delay=0,
        generation=Generation(discovery_search=False),
    )


def raw(url="https://example.org/story", text="星灯写了一段关于绘画的公开感想。" * 8):
    return RawDocument(reference=Reference(url=url), data=text.encode(), mime="text/plain")


def save_doc(store, cfg, source, identity, text, url=None):
    doc = Document(identity=identity, url=url or f"https://example.org/{identity}", title=identity, text=text)
    return store.save_document(cfg.character.id, source, doc, raw(doc.url, text))


def test_disabled_source_and_character_isolation(tmp_path):
    cfg = config(tmp_path, [Source(id="a", channel="web", adapter="web_public"),
                           Source(id="b", channel="web", adapter="web_public", enabled=False)])
    store = Store(cfg.workspace)
    save_doc(store, cfg, "a", "1", "A" * 60)
    save_doc(store, cfg, "b", "2", "B" * 60)
    other = config(tmp_path, name="other")
    save_doc(store, other, "a", "3", "C" * 60)
    assert [r["identity"] for r in store.selected_documents(cfg)] == ["1"]
    assert store.selected_documents(cfg, []) == []
    store.close()


def test_idempotence_updates_and_cross_adapter_identity(tmp_path):
    cfg = config(tmp_path)
    store = Store(cfg.workspace)
    first = save_doc(store, cfg, "local", "post:1", "same text" * 10)
    assert save_doc(store, cfg, "local", "post:1", "same text" * 10) == first
    save_doc(store, cfg, "other_adapter", "post:1", "same text" * 10)
    assert store.status()["documents"] == store.status()["versions"] == 1
    updated = save_doc(store, cfg, "local", "post:1", "new text" * 10)
    assert updated != first
    assert store.status()["versions"] == 2
    assert store.selected_documents(cfg)[0]["id"] == updated
    store.close()


def test_canonical_platform_ids():
    assert canonical("https://twitter.com/someone/status/123?utm_x=a") == canonical("https://x.com/i/status/123")
    assert canonical("https://youtu.be/abcdefghijk") == canonical("https://www.youtube.com/watch?v=abcdefghijk&t=30")
    assert canonical("https://EXAMPLE.org/a?utm_source=x&b=1#part") == "https://example.org/a?b=1"


def test_http_gzip_and_redirect_boundaries():
    def handler(request):
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "https://x.com/a/status/1"})
        return httpx.Response(200, content=gzip.compress("日文と中文".encode()),
                              headers={"content-encoding": "gzip", "content-type": "text/html"})
    client = Http(delay=0, obey_robots=False, transport=httpx.MockTransport(handler))
    assert client.get("https://example.org/a").text == "日文と中文"
    source = Source(id="web", channel="web", adapter="web_public", seeds=["https://example.org/"])
    with pytest.raises(AdapterError, match="outside"):
        client.get("https://example.org/redirect", allowed=lambda u: allowed_url(u, source))


def test_channel_boundaries():
    source = Source(id="web", channel="web", adapter="web_public", allowed_domains=["example.org", "x.com"])
    assert allowed_url("https://example.org/interview", source)
    assert not allowed_url("https://x.com/a/status/1", source)
    assert not allowed_url("file:///etc/passwd", source)
    assert not allowed_url("https://unrelated.org/", source)


def test_subtitle_timestamps_and_unknown_speaker():
    result = parse_subtitles("WEBVTT\n\n00:01.000 --> 00:02.500\nこんにちは\n\n00:03.000 --> 00:04.000\n你好", "unknown")
    assert len(result) == 2
    assert result[0].start == 1 and result[0].duration == 1.5
    assert result[0].speaker is None and result[0].attribution == "unknown"


def test_x_login_wall_is_not_a_document():
    source = Source(id="x", channel="x", adapter="x_public", account="star")
    adapter = XPublic(Http(), source)
    with pytest.raises(AdapterError, match="complete public post"):
        adapter.normalize(RawDocument(reference=Reference(url="https://x.com/star/status/1"),
                                      data=b"<html>Sign in to X</html>", mime="text/html"))


def test_x_wrong_author():
    source = Source(id="x", channel="x", adapter="x_public", account="star")
    data = {"@type": "SocialMediaPosting", "articleBody": "Some public text",
            "author": {"url": "https://x.com/other"}}
    payload = '<script type="application/ld+json">' + json.dumps(data) + "</script>"
    with pytest.raises(AdapterError, match="author"):
        XPublic(Http(), source).normalize(RawDocument(reference=Reference(url="https://x.com/star/status/1"),
                                                      data=payload.encode(), mime="text/html"))


def test_multi_page_interviews_and_duplicates_share_split():
    def item(i, url, text):
        return {"id": str(i), "document": {"url": url, "text": text}}
    docs = [item(1, "https://site.org/post-123.html", "alpha " * 20),
            item(2, "https://site.org/post-123_2.html", "beta " * 20),
            item(3, "https://other.org/duplicate", "alpha " * 20),
            item(4, "https://site.org/different", "gamma " * 20),
            item(5, "https://site.org/fifth", "delta " * 20)]
    splits, clusters = assign_splits(docs)
    assert splits["1"] == splits["2"] == splits["3"]
    assert clusters["1"] == clusters["2"] == clusters["3"]
    assert set(splits.values()) == {"train", "validation", "test"}
    assert assign_splits(docs) == (splits, clusters)


def test_invalid_provenance_and_near_duplicates():
    item = Candidate(category="daily", scenario="练习画画时遇到困难", evidence_ids=["foreign"],
                     messages=[{"role": "user", "content": "画画好难"},
                               {"role": "assistant", "content": "可以先画出你最在意的一小部分，慢慢尝试就好。"}])
    assert "missing_or_foreign_evidence" in validate_candidate(item, {"allowed"}, [])
    assert "duplicate_or_near_duplicate" in validate_candidate(item, {"foreign"}, [item.model_dump()])


def test_local_jsonl_and_rerun(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps({"url": "https://example.org/a", "text": "星灯的原创测试资料。" * 10},
                               ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = config(tmp_path)
    cfg.sources[0].seeds = [str(path)]
    assert collect(cfg, search=False)["accepted"] == 1
    assert collect(cfg, search=False)["accepted"] == 1
    store = Store(cfg.workspace)
    assert store.status()["documents"] == store.status()["versions"] == 1
    store.close()


def test_collection_channel_failure_does_not_stop_others(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("星灯的原创测试资料。" * 10, encoding="utf-8")
    cfg = config(tmp_path, [
        Source(id="x", channel="x", adapter="x_api"),
        Source(id="local", channel="local", adapter="local_import", seeds=[str(path)]),
    ])
    assert collect(cfg, search=False)["accepted"] == 1
    store = Store(cfg.workspace)
    assert any(x["status"] == "unsupported" for x in store.status()["channels"])
    store.close()


def test_plugin_contract(monkeypatch):
    class Plugin:
        api_version = 1
    class EP:
        name = "example"
        def load(self):
            return Plugin
    monkeypatch.setattr("persona_data.adapters.entry_points", lambda **kw: [EP()])
    assert registry()["example"] is Plugin
    Plugin.api_version = 2
    with pytest.raises(ValueError, match="version"):
        registry()


def test_planned_channels_do_not_claim_implementation():
    entries = {x["id"]: x for x in catalog()}
    assert entries["x_api"]["status"] == "planned"
    assert entries["x_public"]["status"] == "experimental"
    assert "x_api" not in registry()


def test_mediawiki_missing_page():
    source = Source(id="wiki", channel="mediawiki", adapter="mediawiki_api",
                    api_url="https://wiki.example.org/w/api.php")
    client = Http(0, transport=httpx.MockTransport(lambda r: httpx.Response(
        200, json={"query": {"pages": [{"missing": True}]}})))
    with pytest.raises(AdapterError, match="missing"):
        MediaWiki(client, source).fetch(Reference(url="https://wiki.example.org/wiki/Missing"))


@pytest.mark.parametrize("target,fail_once", [(10, False), (160, False), (160, True)])
def test_build_export_filters_and_resume(tmp_path, monkeypatch, target, fail_once):
    cfg = config(tmp_path)
    cfg.generation.parallel_batches = 3
    store = Store(cfg.workspace)
    # Distinct original fixtures, not scraped or generated production material.
    words = ["月光", "海浪", "树林", "画笔", "歌声", "茶杯", "星光", "雨滴", "书页", "风声"]
    for i, word in enumerate(words):
        text = f"{word}是星灯在原创测试资料里讨论的主题。" * 10
        save_doc(store, cfg, "local", str(i), text)
    docs = store.selected_documents(cfg)
    splits, _ = assign_splits(docs)
    for doc in docs:
        for j in range(5):
            store.put_evidence(cfg.character.id, doc["id"],
                               {"kind": "style", "quote": doc["document"]["text"][:55] + str(j),
                                "speaker": "星灯", "attribution": "first_person", "confidence": 5,
                                "meaning": "原创测试证据", "source_ids": ["local"]})
    monkeypatch.setattr("persona_data.build.prepare_evidence",
                        lambda cfg, st, documents, teacher: st.evidence_for(cfg.character.id, [d["id"] for d in documents]))

    class Teacher:
        n = 0
        failed = False
        failed_prompt = None
        recovered_prompt = False
        def generate(self, prompt, schema, **kwargs):
            if schema == Profile:
                ids = [e["id"] for e in store.evidence_for(cfg.character.id, [d["id"] for d in docs])
                       if splits[e["version_id"]] == "train"]
                return Profile(style_guide=["自然使用中文，具体而简洁。"], evidence_ids=ids[:5], uncertainty_notes=[])
            if schema == CandidateBatch:
                if fail_once and self.n >= 100 and not self.failed:
                    self.failed, self.failed_prompt = True, prompt
                    raise AdapterError("teacher_unavailable", "fixture failure")
                if prompt == self.failed_prompt:
                    self.recovered_prompt = True
                payload = json.loads(prompt[prompt.index('{"character"'):])
                rows = []
                for req in payload["requests"]:
                    self.n += 1
                    # Unique text prevents this contract test from duplicating the real de-duplication tests.
                    phrase = digest(str(self.n))
                    rows.append({"category": req["category"], "scenario": phrase,
                                 "evidence_ids": [payload["evidence"][0]["id"]],
                                 "messages": [{"role": "user", "content": phrase},
                                              {"role": "assistant", "content": "这是原创中文测试回答。" + phrase}]})
                return CandidateBatch.model_validate({"samples": rows})
            if schema == ReviewBatch:
                payload = json.loads(prompt[prompt.index('{"character"'):])
                return ReviewBatch.model_validate({"reviews": [
                    {"index": i, "accepted": True, "grounding": 5, "naturalness": 5, "style": 5,
                     "reason": "mock"}
                    for i in range(len(payload["candidates"]))]})
            raise AssertionError(schema)

    class Tokens:
        def count(self, conversations):
            return [100] * len(conversations)
    teacher = Teacher()
    if fail_once:
        with pytest.raises(AdapterError, match="fixture failure"):
            build(cfg, target=target, teacher=teacher, tokenizer=Tokens())
    result = build(cfg, target=target, teacher=teacher, tokenizer=Tokens())
    assert result["accepted"] == target
    if fail_once:
        assert teacher.recovered_prompt
        assert all(j["status"] == "completed" for j in store.generation_jobs(cfg.character.id, result["build_id"]))
    root = Path(result["output"])
    assert json.loads((root / "manifest.json").read_text())["counts"] == {
        "train": int(target * .8), "validation": int(target * .1),
        "test": target - int(target * .8) - int(target * .1)}
    assert build(cfg, target=target, teacher=teacher, tokenizer=Tokens())["accepted"] == target
    cfg.sources[0].enabled = False
    with pytest.raises(AdapterError, match="sources changed"):
        export(cfg, store, result["build_id"])
    store.close()
