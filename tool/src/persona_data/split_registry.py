"""Persist source groups across collection runs; quarantine newly connected partitions."""

from __future__ import annotations

import json
from collections import defaultdict

from .models import digest
from .quality import assign_splits, compact, similarity, source_group


def historical_splits(snapshot):
    result = dict(snapshot.get("splits", {}))
    result.update(snapshot.get("lyric_splits", {}))
    if snapshot.get("base_snapshot"):
        result.update(historical_splits(snapshot["base_snapshot"]))
    return result


def assign_persistent(store, character, documents, seed=42):
    db = store.db
    saved = {
        r["version_id"]: dict(r)
        for r in db.execute(
            "SELECT m.*,g.split,g.quarantined FROM split_members m JOIN split_groups g "
            "ON m.character=g.character AND m.group_id=g.id WHERE m.character=?",
            (character,),
        )
    }
    seeds = {}
    if not saved:
        for row in db.execute(
            "SELECT snapshot FROM builds WHERE character=? ORDER BY created_at DESC,id", (character,)
        ):
            seeds = historical_splits(json.loads(row[0]))
            if seeds:
                break
    records = {d["id"]: d for d in documents}
    history = set(saved) | set(seeds)
    if history:
        for row in db.execute(
            "SELECT v.*,d.character FROM versions v JOIN documents d ON d.id=v.document_id "
            "WHERE d.character=?",
            (character,),
        ):
            if row["id"] in history and row["id"] not in records:
                records[row["id"]] = {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "document": json.loads(row["payload"]),
                }
    values = list(records.values())
    parent = {d["id"]: d["id"] for d in values}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for i, left in enumerate(values):
        for right in values[:i]:
            a, b = left["document"], right["document"]
            same_identity = bool(left.get("document_id")) and left.get("document_id") == right.get(
                "document_id"
            )
            same_registered = (
                left["id"] in saved
                and right["id"] in saved
                and saved[left["id"]]["group_id"] == saved[right["id"]]["group_id"]
            )
            if (
                same_identity
                or same_registered
                or source_group(a) == source_group(b)
                or compact(a["text"]) == compact(b["text"])
                or similarity(a["text"], b["text"]) >= 0.78
            ):
                parent[find(left["id"])] = find(right["id"])
    groups = defaultdict(list)
    for item in values:
        groups[find(item["id"])].append(item)
    initial, _ = assign_splits(values, seed) if not saved and not seeds else ({}, {})
    result, clusters, conflicts = {}, {}, []
    with db:
        for members in groups.values():
            previous = [saved[m["id"]] for m in members if m["id"] in saved]
            known = {r["split"] for r in previous}
            known.update(seeds[m["id"]] for m in members if m["id"] in seeds)
            old_ids = sorted({r["group_id"] for r in previous})
            group_id = (
                old_ids[0]
                if old_ids
                else digest(
                    [character, min(m.get("document_id", source_group(m["document"])) for m in members)]
                )
            )
            quarantined = len(known) > 1 or any(r["quarantined"] for r in previous)
            if known:
                split = sorted(known)[0]
            elif initial:
                split = initial[members[0]["id"]]
            else:
                bucket = int(digest([seed, group_id])[:8], 16) % 100
                split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
            db.execute(
                "INSERT INTO split_groups VALUES(?,?,?,?) ON CONFLICT(character,id) "
                "DO UPDATE SET quarantined=MAX(quarantined,excluded.quarantined)",
                (character, group_id, split, int(quarantined)),
            )
            for old_id in old_ids:
                if quarantined:
                    db.execute(
                        "UPDATE split_groups SET quarantined=1 WHERE character=? AND id=?",
                        (character, old_id),
                    )
                db.execute(
                    "UPDATE split_members SET group_id=? WHERE character=? AND group_id=?",
                    (group_id, character, old_id),
                )
            for item in members:
                db.execute(
                    "INSERT OR IGNORE INTO split_members VALUES(?,?,?,?)",
                    (character, item["id"], item.get("document_id", item["id"]), group_id),
                )
                if not quarantined:
                    result[item["id"]], clusters[item["id"]] = split, group_id
            if quarantined:
                conflict = {
                    "group_id": group_id,
                    "versions": sorted(m["id"] for m in members),
                    "previous_splits": sorted(known),
                    "reason": "cross_split_source_group",
                }
                conflicts.append(conflict)
                db.execute(
                    "INSERT OR IGNORE INTO split_conflicts VALUES(?,?,?)",
                    (digest([character, conflict]), character, json.dumps(conflict)),
                )
    selected = {d["id"] for d in documents}
    store.split_report = {
        "policy": "persistent-source-groups-v1",
        "conflicts": conflicts,
        "excluded_versions": sorted(selected - result.keys()),
    }
    return (
        {k: v for k, v in result.items() if k in selected},
        {k: v for k, v in clusters.items() if k in selected},
    )
