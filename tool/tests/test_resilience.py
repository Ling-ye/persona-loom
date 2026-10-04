import json
import os
import subprocess
from pathlib import Path

import pytest

from persona_data.adapters import Base
from persona_data.engine import collect, document_filter
from persona_data.models import (
    Character,
    Config,
    DiscoveryPage,
    Document,
    Generation,
    RawDocument,
    Reference,
    Source,
)
from persona_data.store import Store


def test_plugin_full_flow_and_cursor_resume(tmp_path, monkeypatch):
    state = {"interrupted": False, "fetches": []}

    class Example(Base):
        id = "example"
        def describe(self):
            return {"id": self.id, "channel": "example", "api_version": 1}
        def discover(self, source, cursor=None):
            page = (cursor or {}).get("page", 0)
            return DiscoveryPage(items=[Reference(url=f"https://example.org/{page}")],
                                 cursor={"page": page + 1} if page < 2 else None)
        def fetch(self, reference):
            if reference.url.endswith("/1") and not state["interrupted"]:
                state["interrupted"] = True
                raise KeyboardInterrupt
            state["fetches"].append(reference.url)
            return RawDocument(reference=reference, data=b"fixture", mime="text/plain")
        def normalize(self, raw):
            return [Document(identity=raw.reference.url, url=raw.reference.url,
                             title="星灯", text="星灯的原创分页测试资料。" * 12)]

    monkeypatch.setattr("persona_data.adapters.registry", lambda: {"example": Example})
    cfg = Config(character=Character(id="star", name="星灯"),
                 sources=[Source(id="demo", channel="example", adapter="example")],
                 workspace=str(tmp_path / "db"), generation=Generation(discovery_search=False))
    with pytest.raises(KeyboardInterrupt):
        collect(cfg, search=False)
    assert collect(cfg, search=False)["accepted"] == 2
    assert state["fetches"] == [f"https://example.org/{i}" for i in range(3)]
    store = Store(cfg.workspace)
    assert store.status()["documents"] == 3
    store.close()


def test_current_filters_apply_to_old_documents():
    char = Character(id="star", name="星灯")
    source = Source(id="web", channel="web", adapter="web_public",
                    allowed_domains=["example.org"], since="2025-01-01")
    doc = Document(identity="old", url="https://example.org/a", title="星灯",
                   text="星灯的原创测试资料。" * 12, published_at="2020-01-01")
    assert document_filter(doc, source, char) == "before_range"
    doc.published_at = None
    assert document_filter(doc, source, char) == "date_unknown"
    source.since = None
    doc.url = "https://unselected.org/a"
    assert document_filter(doc, source, char) == "outside_current_source"


def test_administrative_pages_excluded():
    char = Character(id="star", name="星灯")
    source = Source(id="web", channel="web", adapter="web_public", allowed_domains=["example.org"])
    doc = Document(identity="faq", url="https://example.org/faq", title="よくあるご質問 | 星灯",
                   text="星灯のお支払いについて" * 10)
    assert document_filter(doc, source, char) == "administrative_page"


@pytest.mark.skipif(not os.environ.get("PERSONA_LF_PYTHON"), reason="Optional real LF integration")
def test_real_llamafactory_loader(tmp_path):
    root = tmp_path / "original_fixture"
    root.mkdir()
    data = {"messages": [{"role": "system", "content": "使用自然中文回答。"},
                         {"role": "user", "content": "今天想练习画画，从哪里开始？"},
                         {"role": "assistant", "content": "先挑一个你喜欢的小物件，观察轮廓，再试着画下来。"}]}
    (root / "train.jsonl").write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "dataset_info.json").write_text(json.dumps({"persona_train": {
        "file_name": "train.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"}}}), encoding="utf-8")
    script = Path(__file__).parents[1] / "src/persona_data/validate_lf.py"
    result = subprocess.run([os.environ["PERSONA_LF_PYTHON"], str(script), str(root),
                             os.environ["PERSONA_MODEL"], "2048"], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((root / "llamafactory_validation.json").read_text())["passed"]
    from persona_data.generator import Tokenizer
    tokens = Tokenizer(Generation(validation_python=os.environ["PERSONA_LF_PYTHON"],
                                  tokenizer_path=os.environ["PERSONA_MODEL"]))
    try:
        counts = tokens.count([data["messages"], data["messages"] + data["messages"][1:]])
        assert 20 < counts[0] < counts[1] < 2048
    finally:
        tokens.close()



def test_rss_respects_selected_domains():
    import httpx

    from persona_data.adapters import Feed
    from persona_data.http_client import Http

    xml = b"""<rss version="2.0"><channel><title>Fixture</title>
      <item><title>Public interview</title><link>https://example.org/interview</link></item>
      <item><title>Disabled channel</title><link>https://x.com/star/status/1</link></item>
      <item><title>Other site</title><link>https://outside.org/story</link></item>
    </channel></rss>"""
    source = Source(id="feed", channel="rss", adapter="feed", seeds=["https://example.org/feed"],
                    allowed_domains=["example.org"])
    http = Http(0, obey_robots=False, transport=httpx.MockTransport(lambda _: httpx.Response(200, content=xml)))
    result = Feed(http, source).discover(source)
    assert [r.url for r in result.items] == ["https://example.org/interview"]
    assert result.cursor is None
    http.close()


def test_rate_limit_retries_and_robots_denial(monkeypatch):
    import httpx

    from persona_data.http_client import Http
    from persona_data.models import AdapterError

    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(429 if len(calls) < 3 else 200, content=b"ok")
    monkeypatch.setattr("persona_data.http_client.time.sleep", lambda _: None)
    http = Http(0, obey_robots=False, transport=httpx.MockTransport(handler))
    assert http.get("https://example.org/page").status_code == 200
    assert len(calls) == 3
    http.close()

    paths = []
    def deny(request):
        paths.append(request.url.path)
        return httpx.Response(200, content=b"User-agent: *\nDisallow: /\n")
    http = Http(0, transport=httpx.MockTransport(deny))
    with pytest.raises(AdapterError, match="disallows"):
        http.get("https://example.org/private")
    assert paths == ["/robots.txt"]
    http.close()
