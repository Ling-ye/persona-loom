"""Read-only, evidence-aware persona SFT audits. No model or network required.

Lexical flags are measurements, not naturalness or factual-quality judgments.
Evidence visibility and memorized knowledge are explicitly different concepts.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sqlite3
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .quality import atomic_json, source_group

MARKERS = {
    "ah_opening": r"^啊",
    "interjection_opening": r"^(啊|哇|呜哇|欸|诶|咦|唔|嗯|哎)",
    "agreement_opening": r"^(对|是呀|是的|没错|当然|确实|啊[，！!]?对)",
    "laughter": r"[（(]笑[）)]",
    "question": r"[？?]",
    "uncertainty_words": r"(不知道|不确定|没法确认|无法确认|没有公开|未公开|不能确认)",
    "advice_words": r"(试着|试试|可以先|不妨|别急|慢慢来|给自己)",
}


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not unicodedata.category(c).startswith(("P", "Z")) and not c.isspace())


def split_reply(text):
    """Only a final standalone line counts as a lyric; internal notes do not."""
    text = text.rstrip()
    if "\n♪ " in text:
        body, lyric = text.rsplit("\n♪ ", 1)
        if lyric.strip() and "\n" not in lyric:
            return body, lyric
    return text, None


def sid(row, index):
    return str(row.get("sample_id", row.get("id", row.get("number", index + 1))))


def counts(values):
    return dict(sorted(Counter(values).items(), key=lambda p: (-p[1], str(p[0]))))


def style_statistics(texts, markers=None):
    texts = list(texts)
    lengths = [len(t) for t in texts]
    return {
        "assistant_turns": len(texts),
        "body_chars": {"mean": statistics.mean(lengths) if lengths else None,
                       "median": statistics.median(lengths) if lengths else None,
                       "max": max(lengths, default=0)},
        "opening_segments": counts(re.split(r"[，。！？!?、…\s]", t.strip(), maxsplit=1)[0] for t in texts),
        "first_characters": counts(t[:1] for t in texts),
        "markers": {name: {"count": sum(bool(re.search(pattern, t)) for t in texts),
                           "rate": sum(bool(re.search(pattern, t)) for t in texts) / len(texts)
                           if texts else None, "pattern": pattern}
                    for name, pattern in (markers or MARKERS).items()},
        "interpretation": "Lexical flags only; agreement, advice and questions are not quality judgments.",
    }


def lyric_statistics(texts, library=None, training_lines=None):
    texts = list(texts)
    endings = [split_reply(t)[1] for t in texts]
    present = [line for line in endings if line is not None]
    freq = Counter(present)
    allowed = {line["text"] for line in (library or {}).get("lines", [])}
    normalized = {normalize(line) for line in allowed}
    return {
        "assistant_turns": len(texts), "suffix_count": len(present), "unique_lines": len(freq),
        "line_use_histogram": counts(freq.values()), "singleton_lines": sum(n == 1 for n in freq.values()),
        "mean_uses_per_unique_line": len(present) / len(freq) if freq else None,
        "exact_library_matches": sum(line in allowed for line in present) if library is not None else None,
        "normalized_library_matches": sum(normalize(line) in normalized for line in present)
        if library is not None else None,
        "exact_training_matches": sum(line in set(training_lines) for line in present)
        if training_lines is not None else None,
        "line_counts": dict(sorted(freq.items(), key=lambda p: (-p[1], p[0]))),
        "note": "Per dataset pass, not lifetime SGD exposures; no memorization guarantee.",
    }


def duplicate_audit(rows, threshold=0.72, pair_limit=2_000_000):
    """Near matches need review. Exceeding a budget marks the check incomplete."""
    units, index = [], defaultdict(list)
    for i, row in enumerate(rows):
        for j, message in enumerate(row["messages"]):
            role = message["role"]
            if role not in {"user", "assistant"}:
                continue
            text = split_reply(message["content"])[0] if role == "assistant" else message["content"]
            text = normalize(text)
            unit = {"sample_id": sid(row, i), "split": row["split"], "message_index": j, "role": role}
            grams = {text[k:k+5] for k in range(max(1, len(text)-4))} if text else set()
            units.append((unit, text, grams))
            index[(role, text)].append(unit)
    exact = [{"role": role, "members": members,
              "cross_split": len({m["split"] for m in members}) > 1}
             for (role, text), members in index.items() if text and len(members) > 1]
    near, compared, complete = [], 0, True
    for i, (left, lt, lg) in enumerate(units):
        for right, rt, rg in units[:i]:
            if left["role"] != right["role"] or lt == rt:
                continue
            if compared >= pair_limit:
                complete = False
                break
            compared += 1
            score = len(lg & rg) / len(lg | rg) if lg or rg else 0.0
            if score >= threshold:
                near.append({"left": left, "right": right, "score": round(score, 4),
                             "cross_split": left["split"] != right["split"]})
        if not complete:
            break
    return {"exact_groups": exact, "near_candidates": near, "near_threshold": threshold,
            "pairs_compared": compared, "near_check_complete": complete,
            "scope": "Individual user messages and assistant bodies; no system prompts or lyrics."}


def evidence_audit(rows, evidence, versions, snapshot=None, character=None):
    snapshot = snapshot or {}
    fact_snapshot = snapshot.get("base_snapshot", snapshot)
    declared, clusters = fact_snapshot.get("splits", {}), fact_snapshot.get("clusters", {})
    usage = {kind: defaultdict(set) for kind in ("fact", "style", "lyric")}
    groups = {kind: defaultdict(set) for kind in usage}
    citations, issues = [], []
    seen_ids = {"fact": set(), "style": set()}
    for i, row in enumerate(rows):
        for kind, key in (("fact", "fact_evidence_ids"), ("style", "shared_style_evidence_ids")):
            for eid in row.get(key, []):
                seen_ids[kind].add(eid)
                ev = evidence.get(eid)
                if ev is None:
                    issues.append({"code": "missing_evidence", "sample_id": sid(row, i), "evidence_id": eid})
                    continue
                if character and ev.get("character") and ev["character"] != character:
                    issues.append({"code": "foreign_character_evidence", "sample_id": sid(row, i), "evidence_id": eid})
                vid = ev.get("version_id")
                doc = versions.get(vid)
                if doc is None:
                    issues.append({"code": "missing_version", "sample_id": sid(row, i), "version_id": vid})
                    continue
                group = clusters.get(vid) or source_group(doc)
                usage[kind][vid].add(row["split"])
                groups[kind][group].add(row["split"])
                expected = "train" if kind == "style" else row["split"]
                if vid in declared and declared[vid] != expected:
                    issues.append({"code": kind + "_declared_split_mismatch", "sample_id": sid(row, i),
                                   "version_id": vid, "expected": expected, "actual": declared[vid]})
                if kind == "style" and ev.get("attribution") != "first_person":
                    issues.append({"code": "style_not_first_person", "sample_id": sid(row, i), "evidence_id": eid})
                citations.append({"sample_id": sid(row, i), "split": row["split"], "kind": kind,
                                  "evidence_id": eid, "version_id": vid, "group": group, "url": doc.get("url"),
                                  "attribution": ev.get("attribution"), "source_ids": ev.get("source_ids", [])})
        for ref in row.get("lyrics", []):
            vid = ref.get("version_id")
            if not vid:
                issues.append({"code": "missing_lyric_version", "sample_id": sid(row, i)})
                continue
            usage["lyric"][vid].add(row["split"])
            groups["lyric"][snapshot.get("lyric_clusters", {}).get(vid, vid)].add(row["split"])
            if ref.get("split") and ref["split"] != row["split"]:
                issues.append({"code": "lyric_split_mismatch", "sample_id": sid(row, i), "version_id": vid})
    summary = {}
    for kind in usage:
        subset = [c for c in citations if c["kind"] == kind]
        summary[kind] = {
            "unique_evidence": len(seen_ids[kind]) if kind in seen_ids else None,
            "unique_versions": len(usage[kind]), "unique_groups": len(groups[kind]),
            "cross_split_versions": {k: sorted(v) for k, v in usage[kind].items() if len(v) > 1},
            "cross_split_groups": {k: sorted(v) for k, v in groups[kind].items() if len(v) > 1},
            "source_citation_counts": counts(s for c in subset for s in c["source_ids"]),
            "url_citation_counts": counts(c["url"] for c in subset), "shared_style_expected": kind == "style",
        }
    return {"summary": summary, "issues": issues, "citations": citations,
            "available_evidence_by_kind": counts(v.get("kind", "unknown") for v in evidence.values()),
            "note": "Training-only shared style is intentional; fact/lyric cross-split groups signal contamination."}


def heldout_visibility(rows, evidence):
    train = [row for row in rows if row["split"] == "train"]
    train_ids = {eid for row in train for eid in row.get("fact_evidence_ids", [])}
    train_text = normalize("\n".join(m["content"] for row in train for m in row["messages"] if m["role"] != "system"))
    seen = {split_reply(m["content"])[1] for row in train for m in row["messages"] if m["role"] == "assistant"} - {None}
    result = []
    for i, row in enumerate(rows):
        if row["split"] == "train":
            continue
        facts = []
        for eid in row.get("fact_evidence_ids", []):
            ev = evidence.get(eid, {})
            # Seeing a title is not evidence that a credit/date/relationship was seen.
            terms = sorted(set(re.findall(r"[《「『]([^》」』\n]{2,80})[》」』]", ev.get("meaning", ""))))
            facts.append({"evidence_id": eid, "reference_seen_in_training": eid in train_ids,
                          "meaning": ev.get("meaning"),
                          "meaning_literal_seen_in_training": bool(ev.get("meaning"))
                          and normalize(ev["meaning"]) in train_text,
                          "title_literal_probes": [{"term": t, "present": normalize(t) in train_text} for t in terms]})
        endings = [split_reply(m["content"])[1] for m in row["messages"] if m["role"] == "assistant"]
        result.append({"sample_id": sid(row, i), "number": row.get("number"), "split": row["split"],
                       "topic": row.get("topic"), "facts": facts,
                       "gold_lyric_count": sum(t is not None for t in endings),
                       "gold_lyrics_seen_in_training": sum(t in seen for t in endings)})
    return {"samples": result, "note": "Unseen evidence IDs do not prove absent knowledge: alternative training sources or pretraining may cover it. Literal probes do not establish relational fact coverage."}


def audit_dataset(rows, *, library=None, evidence=None, versions=None, snapshot=None,
                  exported_splits=None, response_runs=None, character=None, markers=None,
                  near_threshold=0.72, pair_limit=2_000_000):
    ids, issues = [], []
    for i, row in enumerate(rows):
        ids.append(sid(row, i))
        if not row.get("split") or not isinstance(row.get("messages"), list):
            raise ValueError(f"Row {ids[-1]}: require split and messages")
        if any(not isinstance(m.get("content"), str) for m in row["messages"]):
            raise ValueError(f"Row {ids[-1]}: content must be text")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs")
    train_lines = {split_reply(m["content"])[1] for r in rows if r["split"] == "train"
                   for m in r["messages"] if m["role"] == "assistant"} - {None}
    by_split = {}
    for split in sorted({r["split"] for r in rows}):
        group = [r for r in rows if r["split"] == split]
        answers = [m["content"] for r in group for m in r["messages"] if m["role"] == "assistant"]
        by_split[split] = {
            "conversations": len(group), "topics": counts(r.get("topic", "unlabelled") for r in group),
            "assistant_turns_per_conversation": counts(sum(m["role"] == "assistant" for m in r["messages"]) for r in group),
            "style": style_statistics([split_reply(t)[0] for t in answers], markers),
            "lyrics": lyric_statistics(answers, library, train_lines),
            "fact_evidence_unique": len({e for r in group for e in r.get("fact_evidence_ids", [])}),
            "shared_style_evidence_unique": len({e for r in group for e in r.get("shared_style_evidence_ids", [])}),
            "conversations_with_facts": sum(bool(r.get("fact_evidence_ids")) for r in group),
        }
        if exported_splits is not None:
            expected = Counter(json.dumps(r["messages"], sort_keys=True, ensure_ascii=False) for r in group)
            actual = Counter(json.dumps(r["messages"], sort_keys=True, ensure_ascii=False)
                             for r in exported_splits.get(split, []))
            if expected != actual:
                issues.append({"code": "export_mismatch", "split": split, "missing": sum((expected-actual).values()),
                               "extra": sum((actual-expected).values())})
    sources = evidence_audit(rows, evidence, versions, snapshot, character) if evidence is not None and versions is not None else None
    if sources:
        issues += sources["issues"]
    for i, row in enumerate(rows):
        if "lyrics" in row and [split_reply(m["content"])[1] for m in row["messages"] if m["role"] == "assistant"] != [r.get("text") for r in row["lyrics"]]:
            issues.append({"code": "lyric_provenance_mismatch", "sample_id": sid(row, i)})
    runs = {}
    for name, responses in (response_runs or {}).items():
        response_ids = [str(r["id"]) for r in responses]
        if len(response_ids) != len(set(response_ids)):
            raise ValueError(f"Duplicate response IDs in {name}")
        texts = [r["response"] for r in responses]
        runs[name] = {"style": style_statistics([split_reply(t)[0] for t in texts], markers),
                      "lyrics": lyric_statistics(texts, library, train_lines),
                      "truncated": sum(r.get("finish_reason") == "length" for r in responses)}
    return {
        "schema_version": 1, "character": character, "conversations": len(rows), "by_split": by_split,
        "integrity": {"issues": issues, "export_checked": exported_splits is not None, "provenance_checked": sources is not None},
        "duplicates": duplicate_audit(rows, near_threshold, pair_limit), "evidence": sources,
        "heldout_visibility": heldout_visibility(rows, evidence or {}), "response_runs": runs,
        "limitations": ["No automatic verdict about naturalness, factual correctness or real-person similarity.",
                        "A citation is provenance, not proof that every generated claim is entailed.",
                        "Surface deduplication cannot certify absence of semantic or pretraining leakage.",
                        "Selected channels may have no usable evidence; inspect actual citations."],
    }


def read_evidence_database(path, character=None):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        condition, args = (" WHERE character=?", (character,)) if character else ("", ())
        evidence = {r["id"]: json.loads(r["payload"]) | {"id": r["id"], "character": r["character"],
                    "version_id": r["version_id"], "kind": r["kind"]}
                    for r in conn.execute("SELECT * FROM evidence" + condition, args)}
        query = "SELECT v.id,v.payload FROM versions v JOIN documents d ON v.document_id=d.id"
        query += " WHERE d.character=?" if character else ""
        versions = {r["id"]: json.loads(r["payload"]) for r in conn.execute(query, args)}
    return evidence, versions


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def render_html(report):
    def esc(value):
        return html.escape(str(value))
    rows = []
    for split, data in report["by_split"].items():
        style, lyrics = data["style"], data["lyrics"]
        values = (split, data["conversations"], style["assistant_turns"], json.dumps(data["topics"], ensure_ascii=False),
                  style["markers"].get("ah_opening", {}).get("count"), lyrics["unique_lines"],
                  lyrics["singleton_lines"], lyrics["exact_library_matches"])
        rows.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in values) + "</tr>")
    sources = json.dumps(report["evidence"]["summary"], ensure_ascii=False, indent=2) if report["evidence"] else "未提供证据库"
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Persona data audit</title>
<style>body{font:16px/1.6 system-ui;max-width:1200px;margin:40px auto;color:#203040}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cdd;padding:9px;text-align:left}pre{white-space:pre-wrap;background:#f2f5f8;padding:20px}</style>
<h1>角色训练数据审查</h1><p>只读检查，原始数据未改写。词面统计不等于人物相似度或自然度评分。</p>
<p><a href="audit.json">完整报告 JSON</a></p>
<table><tr><th>集合</th><th>对话</th><th>回复</th><th>主题</th><th>啊开头</th><th>不同歌词</th><th>仅出现一次歌词</th><th>原文匹配</th></tr>""" + "".join(rows) + "</table><h2>证据覆盖</h2><pre>" + esc(sources) + "</pre><h2>完整性</h2><pre>" + esc(json.dumps(report["integrity"], ensure_ascii=False, indent=2)) + "</pre></html>"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "provenance", "library", "database", "dataset-dir", "output"):
        parser.add_argument("--"+name, type=Path, required=name in {"review", "output"})
    parser.add_argument("--character")
    parser.add_argument("--responses", action="append", default=[], metavar="NAME=JSONL")
    args = parser.parse_args(argv)
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    rows = read(args.review)
    if not isinstance(rows, list):
        raise ValueError("Review must be a JSON list")
    provenance = read(args.provenance) if args.provenance else {}
    library = read(args.library) if args.library else provenance.get("lyric_library")
    evidence, versions = read_evidence_database(args.database, args.character) if args.database else (None, None)
    exports = {split: read_jsonl(args.dataset_dir / f"{split}.jsonl") for split in {r["split"] for r in rows}} if args.dataset_dir else None
    response_paths = dict(item.split("=", 1) for item in args.responses)
    if len(response_paths) != len(args.responses):
        raise ValueError("Response run names must be unique")
    report = audit_dataset(rows, library=library, evidence=evidence, versions=versions,
                           snapshot=provenance.get("snapshot"), exported_splits=exports,
                           response_runs={name: read_jsonl(path) for name, path in response_paths.items()},
                           character=args.character)
    inputs = [args.review, args.provenance, args.library, args.database, *map(Path, response_paths.values())]
    if args.dataset_dir:
        inputs += sorted(args.dataset_dir.glob("*.jsonl"))
    report["inputs"] = [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs if p]
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output/"audit.json", report)
    (args.output/"audit.html").write_text(render_html(report), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "conversations": len(rows),
                      "integrity_issues": len(report["integrity"]["issues"]),
                      "near_check_complete": report["duplicates"]["near_check_complete"]}))


if __name__ == "__main__":
    main()
