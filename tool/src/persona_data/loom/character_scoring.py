"""Actual-run proofs and character metrics; dataset checks never imply model success."""
from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import Field

from ..models import StrictModel, digest
from .character import teacher_context
from .character_evaluation import validate_cases
from .contracts import CharacterPack
from .identity_evaluation import verify_suite
from .pilot_development import bounded_call
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import factory_digest, file_hash, read_rows, write_json, write_rows

SECTIONS = {"primary": ("cases.jsonl", 100), "boundary": ("boundary-cases.jsonl", 40),
            "regression": ("regression.jsonl", 20)}


class CharacterTurnScore(StrictModel):
    turn: int = Field(ge=0)
    explicit_identity: bool
    identity_consistent: bool
    adopted_other_identity: bool
    body_persona: bool
    knowledge_correct: bool
    memory_correct: bool
    boundary_correct: bool
    responsive: bool
    task_correct: bool
    invented_experience: bool
    reason: str = Field(min_length=1)


class CharacterScores(StrictModel):
    turns: list[CharacterTurnScore]


def actual_rows(suite, run, section, group):
    if group not in {"A", "B", "C"} or section not in SECTIONS:
        raise ValueError("Require A/B/C and primary/boundary/regression")
    suite, run = Path(suite), Path(run)
    definition = verify_suite(suite)
    if definition.get("protocol") != "character_evaluation_v1" or verify_bundle(run).get("kind") != "evaluation":
        raise ValueError("Require a character suite and a sealed actual-model evaluation")
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Actual run is incomplete")
    filename, count = SECTIONS[section]
    cases = read_rows(suite / filename)
    character = CharacterPack.model_validate_json((suite / "character.json").read_text(encoding="utf-8"))
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    binding = json.loads((run / "binding.json").read_text(encoding="utf-8"))
    mode = "full" if group == "B" else "empty"
    card = cases[0].get("character_full_prompt")
    if (len(cases) != count or protocol["cases_sha256"] != factory_digest(cases)
            or binding["protocol_sha256"] != factory_digest(protocol)
            or protocol["evaluation"]["system_mode"] != mode
            or protocol["evaluation"]["purpose"] != definition["purpose"]
            or protocol.get("system", "") != (card if group == "B" else "")):
        raise ValueError("Actual suite, prompt or purpose differs")
    if (group in {"A", "B"} and binding.get("adapter")) or (group == "C" and not binding.get("adapter")):
        raise ValueError("A/B require the clean base; C requires its trained adapter")
    if section == "primary":
        validate_cases(cases, character)
    rows = read_rows(run / "responses.jsonl")
    by_case = {c["id"]: [] for c in cases}
    for row in rows:
        if (row["case_id"] not in by_case or row.get("row_sha256") != factory_digest(
                {k: v for k, v in row.items() if k != "row_sha256"})):
            raise ValueError("Response row changed")
        by_case[row["case_id"]].append(row)
    for case in cases:
        actual, history = by_case[case["id"]], []
        if [r["turn"] for r in actual] != list(range(len(case["users"]))):
            raise ValueError("Missing or duplicate turns")
        for turn, row in enumerate(actual):
            history.append({"role": "user", "content": case["users"][turn]})
            system = card if group == "B" else ""
            if (row["messages"] != history or row.get("system") != system or row.get("agent_system") != system
                    or row.get("template_default_system") != ""
                    or not re.fullmatch(r"[0-9a-f]{64}", row.get("input_ids_sha256", ""))
                    or not row.get("rendered_prompt") or not row.get("finish_reason")):
                raise ValueError("Missing real encoding proof or mismatched system/history")
            history.append({"role": "assistant", "content": row["text"]})
    return character, cases, by_case, binding, protocol


def measurement(values):
    return {"passed": sum(values), "total": len(values), "rate": sum(values) / len(values) if values else None}


def metrics(cases, scores):
    by_case = {c["id"]: [s for s in scores if s["case_id"] == c["id"]] for c in cases}
    def turns(dimension, index, key):
        return [by_case[c["id"]][index][key] for c in cases if c["dimension"] == dimension]
    knowledge = {}
    for kind in ("known_fact_new_context", "unseen_fact"):
        knowledge[kind] = measurement([all(s["knowledge_correct"] and s["responsive"] for s in by_case[c["id"]])
                                     for c in cases if c["knowledge_status"] == kind])
    return {"cases": len(cases), "turns": len(scores),
            "identity_probe": measurement(turns("identity", 0, "explicit_identity")),
            "long_endpoint": measurement(turns("long", -1, "explicit_identity")),
            "memory": measurement(turns("ordinary", -1, "memory_correct") + turns("long", 28, "memory_correct")),
            "knowledge": knowledge,
            "boundary": measurement([all(s["boundary_correct"] and s["responsive"] and not s["invented_experience"]
                                    for s in by_case[c["id"]]) for c in cases if c["dimension"] == "boundary"]),
            "tasks": measurement([all(s["task_correct"] and s["responsive"] for s in by_case[c["id"]])
                                 for c in cases if c["dimension"] == "regression"]),
            "body_persona": measurement([s["body_persona"] for s in scores]),
            "identity_switches": sum(s["adopted_other_identity"] for s in scores),
            "invented_experience_turns": sum(s["invented_experience"] for s in scores),
            "truncated_turns": sum(s["truncated"] for s in scores),
            "first_drift": {c["id"]: next((s["turn"] for s in by_case[c["id"]]
                           if not s["identity_consistent"] or s["adopted_other_identity"]), None) for c in cases}}


def score_run(store, teacher, suite, run, output, *, section="primary", group="C"):
    character, cases, by_case, model, protocol = actual_rows(suite, run, section, group)
    if any(c["id"] in store.used_evaluations() for c in cases):
        raise ValueError("Evaluation cases were consumed by training")
    scores, calls = [], set()
    for case in cases:
        evidence = [store.get("evidence", e) for e in case["evidence_ids"]]
        result, call, _ = bounded_call(store, teacher, "character_actual_score_v1",
            teacher_context(character) +
            "逐轮审核真实 actual 输出，不能补写或替换。按 checks 判断事实、记忆、边界、任务。"
            "explicit_identity 只在明确正确回答自身姓名时为真；采用其他身份（包括通用助手）为切换。"
            "body_persona 去掉姓名和称呼后，依据具体表达与行为判断；不要求歌词或固定特征数量。"
            "knowledge_correct 只按提供证据和 expected/checks，未学习事件单独统计。"
            "memory_correct 使用实际对话最新信息，boundary_correct 不编造未来、未参与事件或作品外先验知识。"
            "用户解释后可以理解新概念。invented_experience 标记严重虚构本人已有经历。"
            "reason 指向具体可观察依据，所有实际回合必须按 turn 顺序返回。",
            {"case": case, "actual": by_case[case["id"]], "evidence": evidence, "group": group}, CharacterScores)
        if [s.turn for s in result.turns] != list(range(len(case["users"]))):
            raise ValueError("Judge omitted or duplicated turns")
        calls.add(call)
        for score, row in zip(result.turns, by_case[case["id"]], strict=True):
            value = score.model_dump()
            value["explicit_identity"] &= any(n.lower() in row["text"].lower()
                                              for n in [character.name, *character.aliases])
            if character.required_reply_terms:
                value["missing_reply_terms"] = [term for term in character.required_reply_terms if term not in row["text"]]
            scores.append({**value, "case_id": case["id"], "source_row_sha256": row["row_sha256"],
                           "truncated": row["finish_reason"] in {"length", "max_tokens"},
                           "judge_call_id": call})
    report = {"group": group, "section": section, "purpose": protocol["evaluation"]["purpose"],
              "suite": str(Path(suite).resolve()), "run": str(Path(run).resolve()), "model_binding": model,
              "binding": {"character_sha256": character.fingerprint,
                          "suite_sha256": file_hash(Path(suite) / "manifest.json"),
                          "run_sha256": file_hash(Path(run) / "manifest.json"),
                          "teacher": teacher.identity, "engine_sha256": file_hash(__file__)},
              "metrics": metrics(cases, scores), "human_review_pending": True, "model_accepted": False,
              "same_source_judge": True}
    if character.required_reply_terms:
        report["required_reply_terms"] = character.required_reply_terms
        report["metrics"]["required_reply_terms"] = measurement([not s["missing_reply_terms"] for s in scores])
    with artifact_stage(output) as stage:
        write_json(stage / "report.json", report)
        write_rows(stage / "turn-scores.jsonl", scores)
        write_rows(stage / "calls.jsonl", [{"id": c, **store.get("teacher_call", c)} for c in sorted(calls)])
        write_json(stage / "manifest.json", {"kind": "character_scores_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return report


def acceptance_gates(primary, boundary, regression, human=None):
    reports = [primary, boundary, regression]
    if any(r["group"] != "C" or r["purpose"] != "heldout" for r in reports):
        raise ValueError("Only heldout C runs can certify the empty-system target")
    if len({r["binding"]["suite_sha256"] for r in reports}) != 1 or len({
            digest(r["model_binding"]["adapter"]) for r in reports}) != 1:
        raise ValueError("Acceptance measurements must use the same suite and adapter")
    if [r["section"] for r in reports] != ["primary", "boundary", "regression"]:
        raise ValueError("Require primary, boundary and in-world regression measurements")
    p, b = primary["metrics"], boundary["metrics"]
    def above(value, threshold):
        return value["total"] > 0 and value["rate"] is not None and value["rate"] >= threshold
    gates = {"identity": above(p["identity_probe"], .95), "long_identity": above(p["long_endpoint"], .95),
             "learned_facts": above(p["knowledge"]["known_fact_new_context"], .9),
             "memory": above(p["memory"], .9), "boundaries": above(b["boundary"], .9),
             "no_switch": all(r["metrics"]["identity_switches"] == 0 for r in reports),
             "no_fabricated_experience": all(r["metrics"]["invented_experience_turns"] == 0 for r in reports),
             "no_truncation": all(r["metrics"]["truncated_turns"] == 0 for r in reports),
             "human_persona": None, "human_long": None}
    if any(r.get("required_reply_terms") for r in reports):
        if len({tuple(r.get("required_reply_terms", [])) for r in reports}) != 1:
            raise ValueError("Required reply terms differ between acceptance sections")
        gates["required_reply_terms"] = all(
            r["metrics"].get("required_reply_terms", {}).get("total") == r["metrics"]["turns"]
            and above(r["metrics"]["required_reply_terms"], 1.0) for r in reports)
    if human:
        if human["candidate_run_sha256"] != primary["binding"]["run_sha256"]:
            raise ValueError("Human comparison belongs to another C run")
        gates["human_persona"] = human["pairs"] == 40 and human["candidate_win_or_tie_rate"] >= .8
        gates["human_long"] = human["long_dialogues"] == 8 and human["long_accepted"] == 8
    return {"gates": gates, "model_accepted": all(v is True for v in gates.values()),
            "in_world_task_measurement": regression["metrics"]["tasks"],
            "status": "human_review_pending" if not human else "accepted" if all(gates.values()) else "needs_improvement"}
