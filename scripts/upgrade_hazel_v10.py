"""Upgrade an installed, official Hazel V9 snapshot using the sealed local V10 release."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import install_hazel_v9 as v9

from persona_data.loom.store import file_hash, read_rows
from persona_data.models import digest
from persona_loom.catalog import Catalog
from persona_loom.dataset_versions import freeze, load_content, parent_context
from persona_loom.datasets import checked_paths, materialize_records
from persona_loom.state import RunStore

SEAL = "52f80fd683c102409f97d7133244621c52f8dafb88fb0556ed5dfba380288b4f"
PARTS = {"core-v10": (288, 306), "scene-v10": (12, 15)}


def verify(ws):
    src = ws / "hazel-curated-v10"
    manifest = src / "seal.json"
    v9.check(file_hash(manifest) == SEAL, "V10 封存清单已变化")
    seal = v9.read(manifest)
    v9.check(seal["status"] == "sealed" and seal["v9"] == v9.SEAL, "V10 来源版本不符")
    parent = v9.verify(ws)
    for folder, files in (
        (src, seal["files"]),
        (ws, v9.read(src / "split.json")["checks"]),
        (ws, v9.read(src / "crosscheck.json")["drafts"]),
    ):
        for name, expected in files.items():
            v9.check(file_hash(folder / name) == expected, name)
    return src, [
        x["id"]
        for root in (parent, src)
        for x in v9.read(root / "review.json")
        if x["destination"] == "deleted"
    ]


def upgrade_origin(cat, rid):
    current = cat.official_dataset(rid)
    v9.check(current, "只支持从已启用的 V9 升级")
    snapshot = cat.dataset(rid, current)
    installed = snapshot.get("source_release") == SEAL
    if installed:
        v9.check(snapshot.get("parent"), "V10 缺少 V9 父版本")
        parent = cat.dataset(rid, snapshot["parent"])
    else:
        parent = snapshot
    v9.check(parent.get("source_release") == v9.SEAL, "升级起点必须是正式 V9")
    v9.check(parent["counts"] == {"train": 301, "validation": 2}, "V9 记录数量不符")
    return parent, snapshot if installed else None


def inherit(parent, rows, evidence, groups, cases, ledger):
    with checked_paths(parent) as paths:
        old, research, receipts = load_content(paths)
        for key in ("development", "heldout"):
            v9.check(cases[key] == read_rows(paths[key]), "评测分区发生变化")
        v9.check(all(groups.get(k) == v for k, v in v9.read(paths["splits"]).items()), "来源分区变化")
    v9.check(ledger["protected_cases"] == receipts["protected_cases"], "隔离题发生变化")
    v9.check(set(receipts["deleted_ids"]) <= set(ledger["deleted_ids"]), "已删除条目状态变化")
    versions = {x["id"]: x for x in evidence}
    v9.check(all(versions.get(x["id"]) == x for x in research["evidence"]), "V9 逐轮证据发生变化")
    old_rows = {r.id: r for r in old}
    v9.check(len(old_rows) == 303 and old_rows.keys() <= {r.id for r in rows}, "V9 条目不完整")
    # Keep the original signatures, including V9's behavior hash and source receipt.
    for i, row in enumerate(rows):
        if row.id in old_rows:
            original = old_rows[row.id]
            v9.check(
                original.messages == row.messages
                and original.conversation_id == row.conversation_id
                and original.plan.split == row.plan.split
                and original.plan.evidence_ids == row.plan.evidence_ids
                and original.supervised_assistant_indices == row.supervised_assistant_indices,
                f"V9 历史目标发生变化 {row.id}",
            )
            rows[i] = original
            ledger["samples"][row.id] = receipts["samples"][row.id]
    return dict(research, evidence=evidence)


def check_export(snapshot, original):
    v9.check(snapshot["counts"] == {"train": 321, "validation": 2}, "V10 记录数量不符")
    with checked_paths(snapshot) as paths, TemporaryDirectory() as tmp:
        materialize_records(Path(tmp), paths)
        train = read_rows(Path(tmp) / "train.jsonl")
        v9.check(len({x["sample_id"] for x in train}) == 321, "训练目标重复或缺失")
        v9.check(
            [
                {"id": x["sample_id"], "messages": x["messages"], "supervision": x["supervision"]}
                for x in train
            ]
            == original,
            "导出与封存内容、顺序或监督位置不符",
        )
        v9.check(
            len(read_rows(paths["development"])) == 5 and len(read_rows(paths["heldout"])) == 18, "评测集"
        )


def install(ws, home):
    cat = Catalog(RunStore(home))
    (rid,) = [r["id"] for r in cat.roles() if r["name"] == v9.NAME and r["world"] == "VirtuaReal"]
    parent, installed = upgrade_origin(cat, rid)
    (char_id,) = parent["character_ids"]
    src, deleted = verify(ws)
    rows, evidence, groups, cases, ledger, original = v9.collect_release(
        ws, char_id, src, PARTS, SEAL, deleted
    )
    research = inherit(parent, rows, evidence, groups, cases, ledger)
    v9.check(research["character"]["name"] == v9.NAME, "角色不符")
    v9.check(len({r.conversation_id for r in rows if r.plan.split == "train"}) == 300, "会话数量不符")
    snapshot = installed or freeze(
        cat,
        rid,
        parent["id"],
        digest([SEAL, char_id, cases, ledger]),
        rows,
        research,
        groups,
        cases,
        ledger,
        [char_id],
        {"source": "V10", "core": 288, "scene": 12, "targets": 321},
    )
    check_export(snapshot, original)
    ident = snapshot["id"]
    if not installed:
        snapshot.update(name="灰泽满 · V10 正式训练集（300 段）", source_release=SEAL)
        cat.set_official_dataset(rid, ident, snapshot=snapshot, expected_parent=parent["id"])
    data = cat.datasets(rid, include_archived=True)
    v9.check([x["id"] for x in data if x.get("dataset_status") == "official"] == [ident], "正式版本异常")
    v9.check(
        any(x["id"] == parent["id"] and x.get("dataset_status") == "archived" for x in data), "V9 未归档"
    )
    v9.check(cat.training_dataset(rid, "") == ident, "默认训练入口异常")
    context = parent_context(cat, SimpleNamespace(role_id=rid, parent_dataset_id=ident))
    v9.check(len(context["openings"]) == 323, "扩充上下文异常")
    if home == ws / "app":
        v9.write_inventory(ws, rid, ident, data, "V10", PARTS, SEAL)
    print("已核验 V10" if installed else "V9 → V10", ident, "300 段，321 个监督目标")
    if home != ws / "app":
        print("仅验证临时副本。")


if __name__ == "__main__":
    v9.run_installer("V10", install)
