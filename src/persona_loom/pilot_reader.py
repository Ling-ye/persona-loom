"""Read-only pilot cards for the active role and run."""

import html
import json
from urllib.parse import urlsplit

from persona_data.loom.store import read_rows


def pilot_cards(root, research, blueprint, *, full=False):
    pilot = root / ("dialogues.jsonl" if full else "pilot.jsonl")
    if not pilot.is_file():
        return "<p>试样生成后，可在这里逐段查看对话和依据。</p>"
    records = read_rows(pilot)
    if full:
        records = [r for split in ("train", "validation")
                   for r in [r for r in records if r["plan"]["split"] == split][:2]]
    audit_file = root / ("dataset-question-audit.json" if full else "pilot-question-audit.json")
    slots = {}
    if audit_file.is_file():
        slots = {s["record_id"]: s for s in json.loads(audit_file.read_text())["slots"] if s.get("record_id")}
    spans = {e["id"]: e for e in research.get("evidence", [])}
    documents = {d["id"]: d for d in research.get("documents", [])}
    definitions = blueprint.get("competencies", {})
    cards = []
    for n, record in enumerate(records, 1):
        slot = slots.get(record["id"], {})
        plan = record["plan"]
        label = definitions.get(slot.get("competency"), {}).get("label") or plan["category"]
        if full:
            label = ("训练" if plan["split"] == "train" else "验证") + " · " + label
        opening = record["messages"][0]["content"]
        body = [f"<details><summary><strong>{n:02} · {html.escape(label)}</strong>　{html.escape(opening[:65])}</summary>"]
        for m in record["messages"]:
            speaker = "用户" if m["role"] == "user" else "角色"
            body.append(f"<p><b>{speaker}</b>　{html.escape(m['content']).replace(chr(10), '<br>')}</p>")
        if slot:
            body.append("<p><b>独立审核依据</b></p><ul>")
            for f in slot.get("criterion_findings", []):
                criterion = slot["success_criteria"][f["criterion_index"]]
                body.append(f"<li><strong>{html.escape(criterion)}</strong>　{html.escape(f['reason'])}"
                            f"（消息 {f['message_index'] + 1}「{html.escape(f['quote'])}」）</li>")
            body.append("</ul>")
        else:
            for review in record.get("reviews", []):
                body.append("<p><b>独立审核依据</b>　" + html.escape("、".join(review.get("reasons", [])) or review.get("reviewer", "")) + "</p>")
        body.append("<p><b>引用原文</b></p><ul>")
        for eid in plan["evidence_ids"]:
            evidence = spans.get(eid)
            if evidence is None:
                continue
            doc = documents.get(evidence["document_id"], {})
            url = evidence.get("url") or doc.get("url") or ""
            title = html.escape(doc.get("title") or eid[:12])
            if urlsplit(url).scheme in {"http", "https"}:
                title = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{title}</a>'
            attribution = evidence.get("speaker") or "资料叙述"
            body.append(f"<li>{title} · {html.escape(attribution)} · {evidence['start']}–{evidence['end']}"
                        f"<br>「{html.escape(evidence['quote'])}」</li>")
        body.append("</ul></details>")
        cards.append("".join(body))
    title = f"抽查 {len(records)} 段" if full else f"共 {len(records)} 段"
    return f"<p>{title}。展开题目可查看全部轮次、审核理由和原文位置。</p>" + "".join(cards)
