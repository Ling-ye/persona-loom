"""Blind comparisons generated from identical histories, with separate human labels."""
from __future__ import annotations

import html
import json
import random
from pathlib import Path
from typing import Literal

from ..models import StrictModel, digest
from .contracts import BehaviorPack, DialogueRecord
from .generation import CharacterReply
from .store import file_hash, read_rows, write_json, write_rows


class PairJudgment(StrictModel):
    winner: Literal["A", "B", "tie", "neither"]
    reason: str


def prepare_calibration(store, teacher, recipe, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Calibration bundle is immutable")
    records = [DialogueRecord.model_validate(r) for r in store.objects("accepted")
               if r["plan"]["id"].startswith(recipe.id + ":")]
    multi = [r for r in records if r.plan.turns >= 2]
    if len(records) < recipe.calibration_pairs or len(multi) < recipe.calibration_dialogues:
        raise ValueError("Need 40 accepted dialogues and 8 multi-turn dialogues before calibration")
    rng = random.Random(recipe.seed)
    rng.shuffle(records)
    pairs, mapping = [], []
    for record in records[:recipe.calibration_pairs]:
        history = [m.model_dump() for m in record.messages[:-1]]
        pack = BehaviorPack.model_validate(store.get("behavior", record.plan.behavior_id))
        alternative, call_id, _ = teacher.call("calibration_alternative", (
            "针对同一实际对话前缀生成另一种高质量角色回复，遵守行为规则，不能故意写差。"
            "公开经历只能来自证据。不要读取或猜测另一个候选。标注精确正文事实子串和歌词子串。"),
            {"history": history, "behavior": pack.model_dump(),
             "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids],
             "songs": [store.get("song", s) for s in record.plan.song_ids]}, CharacterReply)
        original = record.messages[-1].content
        if original == alternative.content:
            raise ValueError("Calibration alternatives must differ")
        candidates = [("original", original), ("alternative", alternative.content)]
        rng.shuffle(candidates)
        pair_id = digest([record.id, call_id])
        pair = {"id": pair_id, "history": history, "A": candidates[0][1], "B": candidates[1][1],
                "winner": None, "reason": ""}
        judge, judge_call, _ = teacher.call("calibration_judge", (
            "匿名比较同一前缀的两条角色回复，综合正文人物感、情境反应、事实、自然度。"
            "不能把昵称和歌词数量当作人物感。明显无据事实或没有回应用户应判较差；都不合格可 neither。"),
            {"history": history, "A": pair["A"], "B": pair["B"],
             "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids]}, PairJudgment)
        pairs.append(pair)
        mapping.append({"id": pair_id, "record_id": record.id, "A": candidates[0][0], "B": candidates[1][0],
                        "teacher_winner": judge.winner, "teacher_reason": judge.reason, "judge_call": judge_call})
    output.mkdir(parents=True)
    write_rows(output / "blind-pairs.jsonl", pairs)
    write_rows(output / "private-mapping.jsonl", mapping)
    write_rows(output / "multi-turn.jsonl", [{"id": r.id, "messages": [m.model_dump() for m in r.messages],
               "accepted": None, "reason": ""} for r in multi[:recipe.calibration_dialogues]])
    cards = []
    for i, pair in enumerate(pairs, 1):
        cards.append(f"<section><h2>{i}. {pair['id'][:12]}</h2><pre>"
                     + html.escape(json.dumps(pair["history"], ensure_ascii=False, indent=2)) + "</pre>"
                     + "<div class='pair'>" + "".join("<article><h3>" + k + "</h3><p>" +
                     html.escape(pair[k]) + "</p></article>" for k in ("A", "B")) + "</div></section>")
    (output / "review.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>PersonaLoom 匿名校准</title>"
        "<style>body{max-width:1100px;margin:32px auto;font:18px/1.7 sans-serif}.pair{display:flex;gap:24px}"
        "article{flex:1;background:#f5f5f5;padding:20px}pre{white-space:pre-wrap}section{margin-bottom:50px}</style>"
        "<h1>40 组匿名比较</h1><p>请在 blind-pairs.jsonl 填 A、B、tie 或 neither；另审核 multi-turn.jsonl。</p>"
        + "".join(cards), encoding="utf-8")
    write_json(output / "binding.json", {"recipe_sha256": digest(recipe.model_dump()),
               "behavior_id": recipe.behavior_id,
               "behavior_sha256": BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id)).fingerprint,
               "pairs": len(pairs), "dialogues": recipe.calibration_dialogues,
               "blind_sha256": file_hash(output / "blind-pairs.jsonl"),
               "mapping_sha256": file_hash(output / "private-mapping.jsonl"),
               "multi_sha256": file_hash(output / "multi-turn.jsonl")})
    return {"output": str(output), "pairs": len(pairs), "dialogues": recipe.calibration_dialogues,
            "status": "awaiting_human_labels"}


def import_calibration(store, bundle, pairs_path, multi_path, approve_expansion=False):
    bundle = Path(bundle)
    binding = json.loads((bundle / "binding.json").read_text(encoding="utf-8"))
    for name, key in (("blind-pairs.jsonl", "blind_sha256"), ("private-mapping.jsonl", "mapping_sha256"),
                      ("multi-turn.jsonl", "multi_sha256")):
        if file_hash(bundle / name) != binding[key]:
            raise ValueError("Original calibration bundle changed; edit copies for human labels")
    originals = {r["id"]: r for r in read_rows(bundle / "blind-pairs.jsonl")}
    mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
    labels = read_rows(pairs_path)
    if len(labels) != binding["pairs"] or {r["id"] for r in labels} != set(originals):
        raise ValueError("Incomplete/duplicate human comparison labels")
    for row in labels:
        if row["winner"] not in {"A", "B", "tie", "neither"} or not row.get("reason"):
            raise ValueError("Every human comparison requires winner and reason")
        if any(row[k] != originals[row["id"]][k] for k in ("history", "A", "B")):
            raise ValueError("Human labels refer to changed candidates")
    original_multi = {r["id"]: r for r in read_rows(bundle / "multi-turn.jsonl")}
    multi = read_rows(multi_path)
    if len(multi) != binding["dialogues"] or {r["id"] for r in multi} != set(original_multi):
        raise ValueError("Incomplete multi-turn human review")
    for row in multi:
        if type(row["accepted"]) is not bool or not row.get("reason") or row["messages"] != original_multi[row["id"]]["messages"]:
            raise ValueError("Invalid multi-turn review")
    agreements = sum(r["winner"] == mapping[r["id"]]["teacher_winner"] for r in labels)
    result = {"id": digest([binding, labels, multi]), "binding": binding, "pairs": len(labels),
              "dialogues": len(multi), "agreement": agreements / len(labels),
              "human_labels": labels, "multi_turn_reviews": multi,
              "approved_for_expansion": approve_expansion and all(r["accepted"] for r in multi),
              "human_source": {"pairs_sha256": file_hash(pairs_path), "multi_sha256": file_hash(multi_path)}}
    store.put("calibration", result["id"], result)
    for row in multi:
        annotation = {"record_id": row["id"], "accepted": row["accepted"], "reason": row["reason"],
                      "reviewer": "human", "calibration_id": result["id"],
                      "source_sha256": file_hash(multi_path)}
        store.put("human_review", digest(annotation), annotation)
    return result
