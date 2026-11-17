from __future__ import annotations

import json
import re
from datetime import datetime

from .adapters import allowed_url, make_adapter
from .generator import CodexCLI
from .http_client import Http
from .models import AdapterError, Reference, StrictModel, canonical, digest
from .store import Store


class SearchResult(StrictModel):
    urls: list[str]
    coverage_note: str


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def document_filter(document, source, character):
    if source.channel != "local" and not allowed_url(document.url, source):
        return "outside_current_source"
    if source.channel == "x" and source.account and document.author != source.account:
        return "wrong_author"
    if source.channel == "youtube" and source.options.get("allowed_author_urls"):
        if document.metadata.get("author_url") not in source.options["allowed_author_urls"]:
            return "unknown_or_wrong_uploader"
    if re.search(r"利用規約|プライバシー|よくあるご質問|特定商取引|推奨環境|お支払い|アカウントについて", document.title):
        return "administrative_page"
    if re.fullmatch(r"NEWS[｜|].*", document.title.strip(), re.IGNORECASE):
        return "index_page"
    minimum = source.options.get("minimum_body_chars", 1 if source.attribution == "first_person" or document.segments else 40)
    if len(document.text.strip()) < minimum:
        return "empty_or_short"
    if source.attribution == "fiction":
        return "fiction_excluded"
    if source.since or source.until:
        published = document.published_at
        if not published:
            return "date_unknown"
        try:
            date = datetime.fromisoformat(published.replace("Z", "+00:00")).date()
            if source.since and date < datetime.fromisoformat(source.since).date():
                return "before_range"
            if source.until and date > datetime.fromisoformat(source.until).date():
                return "after_range"
        except ValueError:
            return "date_unknown"
    lang = document.language.split("-")[0]
    if lang != "unknown" and source.languages and lang not in source.languages:
        return "language_excluded"
    names = [character.name, *character.aliases]
    if source.channel not in {"local", "x", "youtube"} and source.options.get("require_name", True):
        if not any(name.lower() in (document.title + document.text).lower() for name in names):
            return "unrelated"
    return None


def search_seeds(config, source, teacher):
    if source.channel == "local" or not source.queries:
        return {"urls": [], "coverage_note": "No discovery queries configured"}
    prompt = (
        "Discover public primary source URLs for the following subject and source. Use the languages of the configured source queries. "
        "Return actual original URLs, not search engine URLs, snippets, fan fiction, private or paid pages. "
        "Do not write source body text. Do not infer that the account history is complete. "
        "For YouTube return individual watch URLs. For X return individual posts by the exact account. "
        "The program will independently retrieve each URL.\n"
        + json.dumps({"character": config.character.model_dump(),
                      "source": source.model_dump(exclude={"options"}),
                      "queries": source.queries[:config.generation.discovery_queries_per_source]}, ensure_ascii=False)
    )
    found = teacher.generate(prompt, SearchResult, search=True)
    return {"urls": [u for u in found.urls if allowed_url(u, source)], "coverage_note": found.coverage_note}


def collect(config, channels=None, search=True, http=None, teacher=None):
    store = Store(config.workspace)
    store.configure(config)
    sources = config.selected(channels)
    http = http or Http(config.request_delay)
    totals = {"accepted": 0, "failed": 0, "filtered": 0, "text": 0, "videos": 0}
    search_available = search and config.generation.discovery_search
    try:
        if search_available and teacher is None:
            try:
                teacher = CodexCLI(config.generation, config.workspace)
            except AdapterError as exc:
                store.event(config.character.id, "_discovery", "codex_cli", "", exc.code, str(exc))
                search_available = False
        for original in sources:
            source = original.model_copy(deep=True)
            job_id = None
            try:
                adapter = make_adapter(source, http)
                result = adapter.check(source)
                if result["status"] != "configured":
                    raise AdapterError(result["status"], json.dumps(result, ensure_ascii=False))
                if search_available:
                    try:
                        found = search_seeds(config, source, teacher)
                        store.event(config.character.id, source.id, "codex_cli", "", "discovery_report",
                                    json.dumps(found, ensure_ascii=False))
                        emit("source_discovery", source=source.id, urls=len(found["urls"]),
                             coverage=found["coverage_note"])
                        source.seeds = list(dict.fromkeys(source.seeds + found["urls"]))
                    except AdapterError as exc:
                        store.event(config.character.id, source.id, "codex_cli", "", exc.code, str(exc))
                        emit("search_unavailable", source=source.id, error=str(exc)[-800:])
                        search_available = False
                fingerprint = digest([source.model_dump(), config.character.model_dump()])
                previous = store.job(config.character.id, "collect:" + source.id, fingerprint)
                resumable = previous and previous["status"] in {"running", "paused"}
                state = previous["state"] if resumable else {
                    "cursor": None, "pending": [], "seen": [], "started": False, "done": False, "count": 0,
                }
                job_id = previous["id"] if resumable else None
                job_id = store.save_job(config.character.id, "collect:" + source.id, fingerprint, state, job_id=job_id)
                emit("source_started", source=source.id, adapter=source.adapter, resumed=bool(resumable))
                while state["count"] < source.max_items:
                    if not state["pending"]:
                        if state["done"]:
                            break
                        page = adapter.discover(source, state["cursor"])
                        state["pending"] = [r.model_dump() for r in page.items]
                        state["cursor"], state["started"] = page.cursor, True
                        state["done"] = page.cursor is None
                        store.save_job(config.character.id, "collect:" + source.id, fingerprint, state, job_id=job_id)
                        if not state["pending"] and state["done"]:
                            break
                        if not state["pending"]:
                            continue
                    reference = Reference.model_validate(state["pending"][0])
                    key = canonical(reference.url)
                    if key not in state["seen"]:
                        kind = "videos" if source.channel == "youtube" else "text"
                        limit = config.max_videos if kind == "videos" else config.max_text_documents
                        if totals[kind] >= limit:
                            store.event(config.character.id, source.id, source.adapter, "", "limit_reached")
                            break
                        try:
                            raw = adapter.fetch(reference)
                            documents = adapter.normalize(raw)
                            if not documents:
                                raise AdapterError("empty", "Adapter returned no documents")
                            for doc in documents:
                                reason = document_filter(doc, source, config.character)
                                if reason:
                                    totals["filtered"] += 1
                                    store.event(config.character.id, source.id, source.adapter, doc.url, "filtered", reason)
                                    continue
                                if totals[kind] >= limit:
                                    break
                                version = store.save_document(config.character.id, source.id, doc, raw)
                                totals["accepted"] += 1
                                totals[kind] += 1
                                store.event(config.character.id, source.id, source.adapter, doc.url, "success", version)
                                emit("document_saved", source=source.id, title=doc.title[:100], chars=len(doc.text))
                        except Exception as exc:
                            totals["failed"] += 1
                            code = exc.code if isinstance(exc, AdapterError) else "parse_error"
                            store.event(config.character.id, source.id, source.adapter, reference.url, code, str(exc))
                            emit("fetch_failed", source=source.id, url=reference.url, status=code, error=str(exc)[:250])
                        state["seen"].append(key)
                        state["count"] += 1
                    state["pending"].pop(0)
                    store.save_job(config.character.id, "collect:" + source.id, fingerprint, state, job_id=job_id)
                store.save_job(config.character.id, "collect:" + source.id, fingerprint, state,
                               status="completed", job_id=job_id)
                if not state["count"]:
                    store.event(config.character.id, source.id, source.adapter, "", "no_candidates",
                                "No candidate documents; account-only sources may need search or explicit post URLs")
            except KeyboardInterrupt:
                if job_id:
                    store.save_job(config.character.id, "collect:" + source.id, fingerprint, state,
                                   status="paused", job_id=job_id)
                raise
            except Exception as exc:
                code = exc.code if isinstance(exc, AdapterError) else "adapter_error"
                store.event(config.character.id, source.id, source.adapter, "", code, str(exc))
                emit("source_failed", source=source.id, status=code, error=str(exc)[:500])
        emit("collection_completed", **totals)
        return totals
    finally:
        http.close()
        store.close()
