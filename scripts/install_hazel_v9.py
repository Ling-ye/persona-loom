"""Install the approved local V9 release into a Persona Loom home. Never schedules a job."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from persona_data.loom.contracts import DialogueRecord, EvidenceItem
from persona_data.loom.store import file_hash, read_rows, write_json
from persona_data.models import digest
from persona_loom.catalog import Catalog
from persona_loom.dataset_versions import case_union, freeze, parent_context, record_receipt, samples
from persona_loom.datasets import checked_paths, materialize_records
from persona_loom.state import RunStore

SEAL = "db40925c59c7e9961f1845f9ddfb4ef5f9f35c21091a478742ffbea042f223ba"
NAME = "灰泽满"
PARTS = {"core-v9": (280, 292), "scene-v9": (9, 9)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify(ws):
    src = ws / "hazel-curated-v9"
    seal = read(src / "seal.json")
    check(file_hash(src / "seal.json") == SEAL and seal["status"] == "sealed", "V9 封存清单已变化")
    for folder, files in [(src, seal["files"]), (ws, read(src / "split.json")["checks"])]:
        for name, expected in files.items():
            check(file_hash(folder / name) == expected, name)
    v2 = ws / "hazel-curated-v2"
    check(file_hash(v2 / "exam.json") == read(v2 / "seal.json")["files"]["exam.json"], "exam")
    check(file_hash(ws / "hazel-curated-v8/seal.json") == seal["v8"], "V8")
    return src


def collect(ws, character_id):
    src = verify(ws)
    deleted = [x["id"] for x in read(src / "review.json") if x["destination"] == "deleted"]
    return collect_release(ws, character_id, src, PARTS, SEAL, deleted)


def collect_release(ws, character_id, src, parts, seal, deleted):
    evidence, groups, rows, original = {}, {}, [], []
    ledger = {
        "samples": {},
        "removed_openings": [],
        "source_version": seal,
        "deleted_ids": deleted,
    }

    def add(target, source, sequence, reason, part, split, conversation):
        ident, msg = target["id"], target["messages"]
        n = len(sequence)
        check(n and n * 2 == len(msg) and target["supervision"] == "last_assistant", ident)
        check(ident not in ledger["samples"] and not set(sequence).intersection(ledger["deleted_ids"]), ident)
        refs, group_ids = [], []
        for i, turn in enumerate(sequence):
            item = source[turn]
            question, answer = msg[2 * i]["content"], msg[2 * i + 1]["content"]
            check(answer == item["reply"] and item["review_sha256"] and item["audio_sha256"], turn)
            audio = item["audio_sha256"]
            group = "audio:" + audio
            check(groups.setdefault(group, split) == split, group)
            key = "recording:" + turn
            ref = EvidenceItem(
                id=key,
                document_id=group,
                version_id=item["review_sha256"],
                source_sha256=audio,
                url=item["source"],
                source_type="recording",
                source_ids=[turn],
                quote=answer,
                meaning=answer,
                language="zh",
                speaker=NAME,
                attribution="first_person",
                start=0,
                end=len(answer),
                preceding_question=question,
                addressee_quote=item["recorded_cue"],
                time_locator=str(item["reply_time"]),
                uses=["expression", "reaction"],
                status="eligible",
                group_ids=[group],
                split=split,
                lineage=[],
            ).model_dump(mode="json")
            check(evidence.setdefault(key, ref) == ref, key)
            refs.append(key)
            group_ids.append(group)
        row = DialogueRecord(
            id=ident,
            conversation_id=conversation,
            messages=msg,
            plan={
                "id": ident,
                "split": split,
                "category": "reaction",
                "family": conversation,
                "user_goal": msg[-2]["content"],
                "opening": msg[0]["content"],
                "user_background": "",
                "emotional_cues": "",
                "development": [],
                "ending": msg[-1]["content"],
                "turns": n,
                "context": {},
                "evidence_ids": refs,
                "group_ids": sorted(set(group_ids)),
                "behavior_id": src.name,
                "behavior_sha256": seal,
                "song_ids": [],
                "input_policy": "no_identity_v1",
                "student_system_mode": "empty",
                "character_id": character_id,
            },
            supervised_assistant_indices=[n - 1],
            annotations=[
                {
                    "assistant_index": i,
                    "public_claims": [],
                    "lyric_song_id": None,
                    "lyric_text": None,
                    "traits": [],
                    "distinctive_trait": None,
                    "simulated_reaction": False,
                }
                for i in range(n)
            ],
            lineage=[{"operation": "original", "parent_ids": refs, "actor": NAME}],
            generation_call_ids=[],
        )
        rows.append(row)
        ledger["samples"][ident] = record_receipt(
            row,
            "sealed_recording",
            source_version=seal,
            target_sha256=digest(target),
            part=part,
            reason=reason,
        )
        if split == "train":
            original.append(target)

    for part, (dialogues, targets) in parts.items():
        root = src / part
        sources, origins = read(root / "sources.json"), read(root / "origins.json")
        train = read_rows(root / "train.jsonl")
        full = read_rows(root / "conversations.jsonl")
        by_first = {origins[x["id"]]["sequence"][0]: x for x in full}
        check(len(full) == len(by_first) == dialogues and len(train) == targets, part)
        check({r["id"] for r in train} == set(origins), part)
        for target in train:
            meta = origins[target["id"]]
            seq = meta["sequence"]
            conversation = by_first[seq[0]]
            check(conversation["messages"][: len(target["messages"])] == target["messages"], target["id"])
            check(
                all(sources[k]["status"] == "exported" and sources[k]["split"] == "train" for k in seq), part
            )
            check(
                target["messages"][0]["content"].startswith("【直播背景】") == part.startswith("scene-"), part
            )
            add(target, sources, seq, meta["reason"], part, "train", conversation["id"])

    v2 = ws / "hazel-curated-v2"
    refs = read(v2 / "references.json")
    check(set(refs) == {"V1", "V2"}, "validation")
    for key, entry in refs.items():
        (turn,) = entry["turns"]
        msg = [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": turn["assistant"]}]
        item = {
            "reply": turn["assistant"],
            "recorded_cue": turn["user"],
            "audio_sha256": entry["audio"],
            "source": entry["source_url"],
            "reply_time": turn["start"],
            "review_sha256": file_hash(v2 / "references.json"),
        }
        add(
            {"id": key, "messages": msg, "supervision": "last_assistant"},
            {key: item},
            [key],
            entry["rule"],
            "validation",
            "validation",
            key,
        )
    cases = {}
    reserved = read(ws / "hazel-curated-v7/reserved.json")
    for split, filename in [("development", "dev.json"), ("heldout", "exam.json")]:
        cases[split] = [
            dict(c, group_id="frozen:" + digest(c["users"]), evidence_ids=[]) for c in read(v2 / filename)
        ]
    check(all(any(c["users"] == k["users"] for k in reserved) for c in cases["development"]), "dev")
    ledger["protected_cases"] = case_union(
        *cases.values(),
        reserved,
        read(ws / "hazel-curated-v7/diagnostic.json"),
        [{"users": [q]} for q in read(ws / "hazel-curated-v3/held.json")],
    )
    return rows, list(evidence.values()), groups, cases, ledger, original


def install(ws, home):
    cat = Catalog(RunStore(home))
    (role,) = [r for r in cat.roles() if r["name"] == NAME and r["world"] == "VirtuaReal"]
    rid = role["id"]
    prior = cat.official_dataset(rid)
    if prior:
        check(cat.dataset(rid, prior).get("source_release") == SEAL, "已有其他正式版本，禁止回退")
    historic = [d for d in cat.datasets(rid, include_archived=True) if d["id"] != prior]
    check(prior or historic, "工作台需要已登记的灰泽满角色及历史数据集")
    template = cat.dataset(rid, prior) if prior else historic[0]
    (char_id,) = template["character_ids"]
    with checked_paths(template) as paths:
        character = read(paths["research"])["character"]
    check(character["name"] == NAME, "角色不符")
    rows, evidence, groups, cases, ledger, original = collect(ws, char_id)
    research = {
        "character": character,
        "evidence": evidence,
        "documents": [],
        "ready": True,
        "failures": [],
        "gaps": [],
        "conflicts": [],
    }
    approval = digest([SEAL, char_id, cases, ledger])
    snapshot = freeze(
        cat,
        rid,
        "",
        approval,
        rows,
        research,
        groups,
        cases,
        ledger,
        [char_id],
        {"source": "V9", "core": 280, "scene": 9, "targets": 301},
    )
    snapshot.update(name="灰泽满 · V9 正式训练集（289 段）", source_release=SEAL)
    ident = snapshot["id"]
    check(not prior or prior == ident, "正式版本标识发生变化")
    check(snapshot["counts"] == {"train": 301, "validation": 2}, "训练数量异常")
    with checked_paths(snapshot) as paths, TemporaryDirectory() as tmp:
        materialize_records(Path(tmp), paths)
        train = read_rows(Path(tmp) / "train.jsonl")
        check(
            [
                {"id": x["sample_id"], "messages": x["messages"], "supervision": x["supervision"]}
                for x in train
            ]
            == original,
            "训练内容或顺序变化",
        )
        check(len({row.conversation_id for row in rows if row.plan.split == "train"}) == 289, "会话计数")
        check(len({r["sample_id"] for r in train}) == 301, "目标重复")
        check(len(read_rows(paths["development"])) == 5 and len(read_rows(paths["heldout"])) == 18, "评测集")
    cat.set_official_dataset(rid, ident, snapshot=snapshot)
    data = cat.datasets(rid, include_archived=True)
    check([r["id"] for r in data if r.get("dataset_status") == "official"] == [ident], "正式集异常")
    check(cat.training_dataset(rid, "") == ident, "默认训练集异常")
    check(samples(cat, rid, ident, "train", limit=1)["total"] == 301, "样本页")
    context = parent_context(cat, SimpleNamespace(role_id=rid, parent_dataset_id=ident))
    check(len(context["openings"]) == 303, "扩充前文异常")
    print("role", rid, "version", ident, "protected", len(context["cases"]), "train", len(train), flush=True)
    if home != ws / "app":
        print("仅验证副本，未修改工作台。")
        return
    write_inventory(ws, rid, ident, data, "V9", PARTS, SEAL)


def write_inventory(ws, rid, ident, data, version, parts, seal):
    src = "hazel-curated-" + version.lower()
    out = ws / "hazel-official"
    out.mkdir(mode=0o700, exist_ok=True)
    archive = out / "archive"
    archive.mkdir(exist_ok=True)
    older = [d for d in data if d.get("dataset_status") == "archived"]
    write_json(
        archive / "workbench.json",
        [{k: d.get(k) for k in ("id", "name", "parent", "counts", "dataset_status")} for d in older],
    )
    history = [p for p in sorted(ws.glob("hazel-*")) if p.is_dir() and p.name not in (src, "hazel-official")]
    write_json(
        archive / "sources.json",
        [
            {"path": p.name, "type": "historical" if p.name.startswith("hazel-curated-v") else "reference"}
            for p in history
        ],
    )
    write_json(
        out / "current.json",
        {
            "role": rid,
            "name": NAME,
            "version": version,
            "dataset_id": ident,
            "source": src,
            "seal_sha256": seal,
            "train": [
                {"path": f"{src}/{k}/train.jsonl", "dialogues": v[0], "targets": v[1], "passes": 1}
                for k, v in parts.items()
            ],
            "dialogues": sum(n for n, _ in parts.values()),
            "targets": sum(n for _, n in parts.values()),
            "supervision": "last_assistant",
            "extension_parent": ident,
            "archived": len(older),
        },
    )
    print("archived", len(older), "historical/reference folders", len(history))


def backup(source, dest):
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as c, sqlite3.connect(dest) as target:
        c.backup(target)
        check(target.execute("PRAGMA quick_check").fetchone() == ("ok",), "工作台数据库副本校验失败")
    dest.chmod(0o600)


def run_installer(version, install):
    ap = argparse.ArgumentParser(description=f"验证本机 {version}，默认只在临时副本试运行。")
    ap.add_argument("workspace", type=Path, help="含 app 与封存训练集的工作区")
    ap.add_argument("--activate", action="store_true", help="备份并登记唯一正式版，归档历史版本")
    args = ap.parse_args()
    ws = args.workspace.resolve()
    home = ws / "app"
    db = home / "runs.sqlite"
    check(db.is_file(), "找不到工作台")
    with TemporaryDirectory() as tmp:
        backup(db, Path(tmp) / "runs.sqlite")
        install(ws, Path(tmp))
    if args.activate:
        out = ws / "hazel-official"
        out.mkdir(mode=0o700, exist_ok=True)
        dest = out / f"before-{version.lower()}.sqlite"
        if not dest.exists():
            with TemporaryDirectory(dir=out) as temp:
                saved = Path(temp) / dest.name
                backup(db, saved)
                dest.hardlink_to(saved)
        install(ws, home)


def main():
    run_installer("V9", install)


if __name__ == "__main__":
    main()
