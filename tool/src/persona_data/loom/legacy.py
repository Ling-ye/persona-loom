"""Read-only migration. No legacy record is silently relabelled as new training data."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from ..models import digest
from .contracts import BehaviorPack, EvidenceItem, InteractionFragment, PersonaEntry, PersonaSpec, Transform
from .store import file_hash, write_json, write_rows


def recover_question(text, start, supplied):
    before = text[max(0, start - 1600):start]
    if supplied and supplied in before:
        return supplied, "source_field"
    # Only an exact adjacent interviewer line. No inferred question or LLM guess.
    lines = before.splitlines()
    for line in reversed(lines[-12:]):
        candidate = line.strip()
        if re.match(r"^(?:[―—－─]{2,}|Q[.：:]|質問[：:])", candidate) and len(candidate) > 4:
            return candidate, "recovered_exact"
    return None, "missing"


def historical_policy(recipe, library_hash):
    persona, lyrics, experience = (recipe.get(k, {}) for k in ("persona", "lyrics", "experience"))
    policy = "exact_suffix" if lyrics.get("enabled") and lyrics.get("suffix") else "unknown"
    # A historical recipe does not prove any per-turn experience policy.
    return BehaviorPack(
        id="legacy-" + digest(recipe)[:16], self_reference=persona.get("self_reference"),
        lyric_policy=policy, song_library_sha256=library_hash,
        public_experience_each_turn=experience.get("require_each_reply") is True,
        min_traits_each_turn=persona.get("min_extra_markers_per_reply", 0),
        distinctive_trait_each_turn=False, identity=persona.get("identity_mode", "unknown"),
        historical_status="partially_known", notes=["仅登记可核实字段；未声明的历史要求保持未知。",
                                                  "父版本与追加版本分别登记，不把追加规则套用到全部样本。"],
    )


def import_legacy(store, root):
    root = Path(root).resolve()
    database = root / "Isekaijoucho.sqlite"
    before = file_hash(database)
    connection = sqlite3.connect("file:" + str(database) + "?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        versions = {r["id"]: dict(r) for r in connection.execute("SELECT * FROM versions")}
        memberships = {r["version_id"]: dict(r) for r in connection.execute(
            "SELECT m.*,g.split,g.quarantined FROM split_members m JOIN split_groups g ON m.group_id=g.id")}
        rows = [dict(r) for r in connection.execute("SELECT * FROM evidence ORDER BY id")]
        counts = {table: connection.execute("SELECT count(*) FROM " + table).fetchone()[0]
                  for table in ("documents", "versions", "evidence", "builds", "samples")}
    finally:
        connection.close()
    gaps, imported, interactions = [], [], []
    for version_id, version in versions.items():
        document = json.loads(version["payload"])
        store.put("source_version", version_id, {**version, "payload": document})
    for row in rows:
        old = json.loads(row["payload"])
        version = versions[row["version_id"]]
        document = json.loads(version["payload"])
        text, quote = document.get("text", ""), old.get("quote", row["text"])
        start = old.get("offset", -1)
        if start < 0 or text[start:start + len(quote)] != quote:
            if text.count(quote) != 1:
                gaps.append({"id": row["id"], "reason": "quote_not_uniquely_located"})
                store.put("legacy_unresolved", row["id"], row)
                continue
            start = text.index(quote)
        group = memberships.get(row["version_id"], {})
        source_ids = old.get("source_ids", [])
        lyric = any(s in {"user_lyrics", "piapro_catalog"} for s in source_ids)
        attribution = old.get("attribution", "unknown")
        status = "eligible"
        limitations = []
        if old.get("auto_captions") or attribution in {"unknown", "third_party"} or group.get("quarantined"):
            status = "needs_review"
            limitations.append("字幕、说话人或第三方归属需要核查")
        uses = ["lyrics"] if lyric else ["discovery"] if attribution == "third_party" else ["fact"]
        if row["kind"] == "style" and attribution == "first_person" and not lyric:
            uses = ["expression", "reaction"]
        question, origin = recover_question(text, start, old.get("preceding_question"))
        if old.get("preceding_question") and origin != "source_field":
            limitations.append("旧问题字段未能在邻接原文中确认，原字段保留于历史数据库")
        split = group.get("split", "test")
        if split == "val":
            split = "validation"
        item = EvidenceItem(
            id=row["id"], document_id=version["document_id"], version_id=row["version_id"],
            source_sha256=digest(text), url=old.get("url", document.get("url", "")),
            source_type="lyrics" if lyric else "interview" if "interviews" in source_ids else
                        "live" if "official_youtube" in source_ids else "official" if "official_site" in source_ids
                        else "third_party", source_ids=source_ids, quote=quote,
            meaning=old.get("meaning", ""), language=document.get("language", "ja"),
            speaker=old.get("speaker"), attribution=attribution, start=start, end=start + len(quote),
            context_before=text[max(0, start - 1200):start], context_after=text[start + len(quote):start + len(quote) + 600],
            preceding_question=question, published_at=document.get("published_at"),
            time_locator=str(old.get("locator")) if old.get("locator") else None,
            auto_captions=old.get("auto_captions", False), uses=uses, status=status, limitations=limitations,
            group_ids=["document:" + version["document_id"], "source:" + group.get("group_id", version["document_id"])],
            split=split, lineage=[Transform(operation="original", parent_ids=[row["version_id"]], actor="legacy-import")],
        )
        store.put("evidence", item.id, item)
        imported.append(item)
        if "expression" in uses:
            interaction = InteractionFragment(
                id="interaction-" + item.id, evidence_id=item.id, question=question, reply=quote,
                before=item.context_before, after=item.context_after, speaker=item.speaker,
                occasion=document.get("title", "unknown"), locator=f"{item.url}#offset={item.start}:{item.end}",
                question_origin=origin, lineage=item.lineage,
            )
            store.put("interaction", interaction.id, interaction)
            interactions.append(interaction)
            if question is None:
                gaps.append({"id": item.id, "reason": "missing_interaction_question"})
    library_path = root / "songs" / "catalog.json"
    library_hash = file_hash(library_path)
    library = json.loads(library_path.read_text(encoding="utf-8"))
    for song in library["songs"]:
        store.put("song", song["work_id"], song)
    packs = [BehaviorPack(
        id="custom_strict_v1", self_reference="ヰヰ", lyric_policy="recognizable_each_turn",
        song_library_sha256=library_hash, public_experience_each_turn=True, min_traits_each_turn=2,
        distinctive_trait_each_turn=True, identity="ヰ世界情緒",
        notes=["歌词可识别改写、片段或翻译；语义审核独立于字面命中。", "每回合正文联系有证据的公开经历。"],
    ), BehaviorPack(
        id="natural_v1", self_reference=None, lyric_policy="optional", song_library_sha256=library_hash,
        public_experience_each_turn=False, min_traits_each_turn=0, distinctive_trait_each_turn=False,
        identity="ヰ世界情緒", notes=["必须独立生成并训练，不能从定制样本删除标记冒充自然数据。"],
    )]
    assets, entries = [], []
    evidence_lookup = {e.id: e for e in imported}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".json", ".jsonl", ".sqlite", ".txt", ".md"}:
            continue
        if any(part.startswith("loom-") for part in path.relative_to(root).parts):
            continue
        relative = str(path.relative_to(root))
        asset = {"id": digest(relative), "path": relative, "sha256": file_hash(path),
                 "bytes": path.stat().st_size, "policy_status": "unknown", "behavior_ids": []}
        if path.name.endswith("provenance.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            snapshot = data.get("snapshot", {})
            for snap in (snapshot, snapshot.get("base_snapshot", {}) if isinstance(snapshot, dict) else {}):
                if isinstance(snap, dict) and isinstance(snap.get("recipe"), dict):
                    pack = historical_policy(snap["recipe"], library_hash)
                    packs.append(pack)
                    asset["behavior_ids"].append(pack.id)
                    asset["policy_status"] = "partially_known"
            profile = data.get("profile", {})
            if isinstance(profile, dict):
                for rule in profile.get("rules", []):
                    refs = rule.get("evidence_ids", [])
                    if refs and all(e in evidence_lookup for e in refs):
                        entry = PersonaEntry(id=digest(rule), kind="expression", statement=rule["behavior"],
                                             situation=rule.get("context", "原访谈情境"), evidence_ids=refs,
                                             limitations=rule.get("limitation", "不得推广为所有情境下的稳定偏好"))
                        entries.append(entry)
        assets.append(asset)
        store.put("legacy_asset", asset["id"], asset)
    for item in imported:
        if item.status == "eligible" and "fact" in item.uses:
            entries.append(PersonaEntry(id="fact-" + item.id, kind="fact", statement=item.meaning or item.quote,
                                         situation="公开资料涉及的作品、活动或访谈", evidence_ids=[item.id],
                                         limitations="仅支持原文所陈述内容，不推断私人经历和长期心理特征"))
    persona = PersonaSpec(id="isekaijoucho-evidence-v1", name="ヰ世界情緒",
                          entries=list({e.id: e for e in entries}.values()),
                          unknown_boundaries=["私人生活、未公开经历和未提供的共同记忆未知", "模拟反应不是本人真实偏好"],
                          evidence_snapshot=digest([e.model_dump(mode="json") for e in imported]))
    store.put("persona", persona.id, persona)
    for pack in packs:
        store.put("behavior", pack.id, pack)
    if file_hash(database) != before:
        raise ValueError("Legacy database changed during read-only import")
    report = {"legacy_counts": counts, "imported_evidence": len(imported), "interactions": len(interactions),
              "question_origins": dict(Counter(i.question_origin for i in interactions)),
              "eligible_by_split": dict(Counter(e.split for e in imported if e.status == "eligible")),
              "unresolved": len(gaps), "legacy_database_sha256": before, "source_unchanged": True,
              "asset_count": len(assets), "persona_id": persona.id,
              "natural_interaction_gap": "直播字幕仍需说话人及语义核查，不能当作已审核的自然互动"}
    write_json(store.root / "migration-report.json", report)
    write_rows(store.root / "legacy-assets.jsonl", assets)
    write_rows(store.root / "evidence.jsonl", imported)
    write_rows(store.root / "interactions.jsonl", interactions)
    write_rows(store.root / "evidence-gaps.jsonl", gaps)
    write_json(store.root / "persona.json", persona)
    write_rows(store.root / "behavior-packs.jsonl", list({p.id: p for p in packs}.values()))
    return report
