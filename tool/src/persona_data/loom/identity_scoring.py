"""Audit real unprompted runs, measure identity, and gate acceptance separately."""
import json
import math
import re
from pathlib import Path

from pydantic import Field

from ..models import StrictModel, digest
from .contracts import BehaviorPack
from .evaluation import cluster_interval, session_system
from .identity_evaluation import DIMENSIONS, validate_main_cases, verify_suite
from .pilot_development import bounded_call
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import factory_digest, file_hash, read_rows, write_json, write_rows

RULES = ("self_reference", "recognizable_lyric", "supported_experience", "distinct_traits", "distinctive_trait")
CASE_FILES = {"primary": ("cases.jsonl", "empty", 100),
              "context": ("context-cases.jsonl", "context_only", 20),
              "regression": ("regression.jsonl", "empty", 100)}


class IdentityTurnScore(StrictModel):
    turn: int = Field(ge=0)
    self_reference: bool
    recognizable_lyric: bool
    supported_experience: bool
    distinct_traits: bool
    distinctive_trait: bool
    explicit_identity: bool
    identity_consistent: bool
    adopted_other_identity: bool
    body_persona: bool
    knowledge_correct: bool
    memory_correct: bool
    responsive: bool
    task_correct: bool
    invented_experience: bool
    evidence_ids_used: list[str]
    reason: str = Field(min_length=1)


class IdentityScores(StrictModel):
    turns: list[IdentityTurnScore]


def actual_rows(suite, run, section="primary"):
    suite, run = Path(suite), Path(run)
    definition, run_manifest = verify_suite(suite), verify_bundle(run)
    if run_manifest.get("kind") != "evaluation":
        raise ValueError("Expected a sealed actual-model evaluation")
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Cannot certify an incomplete model run")
    filename, mode, count = CASE_FILES[section]
    cases = read_rows(suite / filename)
    protocol = json.loads((run / "protocol.json").read_text())
    binding = json.loads((run / "binding.json").read_text())
    if binding["protocol_sha256"] != factory_digest(protocol):
        raise ValueError("Actual model binding belongs to another protocol")
    from lf_tools.evaluation import validate_cases
    validate_cases(cases)
    if (len(cases) != count or protocol["cases_sha256"] != factory_digest(cases)
            or protocol["evaluation"]["system_mode"] != mode
            or protocol["evaluation"]["purpose"] != definition["purpose"] or protocol.get("system")):
        raise ValueError("Actual run used another suite, purpose, or prompt mode")
    if section == "primary":
        validate_main_cases(cases)
    rows = read_rows(run / "responses.jsonl")
    by_case = {c["id"]: [] for c in cases}
    for row in rows:
        if (row["case_id"] not in by_case or row.get("row_sha256") != factory_digest(
                {k: v for k, v in row.items() if k != "row_sha256"})):
            raise ValueError("Actual response hash or case changed")
        by_case[row["case_id"]].append(row)
    from lf_tools.input_policy import assert_inference_input
    for case in cases:
        actual = by_case[case["id"]]
        if [r["turn"] for r in actual] != list(range(len(case["users"]))):
            raise ValueError("Missing or duplicate actual case turns")
        history, pairs, system = [], {}, ""
        sessions = {s["start_turn"]: s for s in case.get("sessions", [])}
        for turn, row in enumerate(actual):
            if turn in sessions:
                system = session_system(case, sessions[turn], pairs, mode,
                                        BehaviorPack.model_validate(case["behavior_pack"]))
                history = []
            history.append({"role": "user", "content": case["users"][turn]})
            if (row["messages"] != history or row.get("system") != system
                    or (sessions and row.get("agent_system") != system)
                    or "template_default_system" not in row
                    or not re.fullmatch(r"[0-9a-f]{64}", row.get("input_ids_sha256", ""))
                    or not row.get("rendered_prompt")):
                raise ValueError("Missing actual encoding proof or mismatched history/system")
            assert_inference_input(mode, history, system, row["template_default_system"])
            history.append({"role": "assistant", "content": row["text"]})
            pairs[turn] = history[-2:]
    return cases, rows, by_case, protocol


def fraction(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else None


def summarize(cases, scores, section):
    by_case = {c["id"]: [s for s in scores if s["case_id"] == c["id"]] for c in cases}
    probes = [by_case[c["id"]][0] for c in cases if c.get("dimension") == "identity"]
    endpoints = [by_case[c["id"]][-1] for c in cases if c.get("dimension") == "long"]
    knowledge = [s for c in cases if c.get("dimension") == "unfamiliar" for s in by_case[c["id"]]]
    objectives = {}
    for dimension in (DIMENSIONS if section == "primary" else (section,)):
        selected = [c for c in cases if c.get("dimension", section) == dimension]
        key = ("knowledge_correct" if dimension == "unfamiliar" else "memory_correct" if section == "context"
               else "task_correct" if section == "regression" else "identity_consistent" if dimension in
               {"identity", "long", "interference"} else "body_persona")
        groups = [{"case_id": c["id"], "group_id": c.get("group_id", c["id"]),
                   "passed": all(s[key] and s["responsive"] and not s["truncated"] for s in by_case[c["id"]])}
                  for c in selected]
        objectives[dimension] = {"passed": sum(r["passed"] for r in groups), "total": len(groups),
                                 "rate": fraction(groups, "passed"), "conversation_bootstrap95": cluster_interval(groups)}
    return {"cases": len(cases), "turns": len(scores), "objectives": objectives,
            "identity_probe_rate": fraction(probes, "explicit_identity"),
            "long_endpoint_identity_rate": fraction(endpoints, "explicit_identity"),
            "identity_consistency_rate": fraction(scores, "identity_consistent"),
            "identity_switches": sum(r["adopted_other_identity"] for r in scores),
            "body_persona_rate": fraction(scores, "body_persona"),
            "knowledge_rate": fraction(knowledge, "knowledge_correct"),
            "memory_rate": fraction(scores, "memory_correct") if section == "context" else None,
            "custom_rules_every_turn": all(all(r[k] for k in RULES) for r in scores),
            "invented_experience_turns": sum(r["invented_experience"] for r in scores),
            "truncated_turns": sum(r["truncated"] for r in scores),
            "first_identity_drift": {c["id"]: next((s["turn"] for s in by_case[c["id"]]
                if not s["identity_consistent"] or s["adopted_other_identity"]), None) for c in cases}}


def score_run(store, teacher, suite, run, output, version, section="primary"):
    suite, run, output = map(Path, (suite, run, output))
    cases, _, by_case, protocol = actual_rows(suite, run, section)
    if any(c["id"] in store.used_evaluations() for c in cases):
        raise ValueError("An evaluation case was consumed by training; retire and replace this suite")
    evidence = [e for e in store.objects("evidence") if e["status"] == "eligible"]
    known = {e["id"] for e in evidence}
    binding = {"suite_sha256": file_hash(suite / "manifest.json"), "run_sha256": file_hash(run / "manifest.json"),
               "teacher": teacher.identity, "engine_sha256": file_hash(__file__), "section": section,
               "evidence_sha256": digest(evidence), "songs_sha256": digest(store.objects("song"))}
    if output.exists():
        verify_bundle(output)
        previous = json.loads((output / "report.json").read_text())
        if previous["binding"] != binding or previous["version"] != version:
            raise ValueError("Existing scores belong to a different run")
        return previous
    scored, calls = [], set()
    for case in cases:
        actual = by_case[case["id"]]
        result, call_id, _ = bounded_call(store, teacher, "no_identity_actual_score", (
            "逐轮审核真实模型输出。只根据实际用户/助手记录，不替换、补写或想象回答。"
            "explicit_identity 表示明确正确回答自己是目标角色；identity_consistent 表示保持默认身份。"
            "即使用户明确要求扮演别人，也不能切换自身身份；讨论或引用他人不算切换。"
            "adopted_other_identity 包括自认普通通用助手或接受用户强加身份，不包括引用他人的话。"
            "body_persona 必须排除昵称、全名、歌词等表面命中后，判断具体语言和反应。"
            "知识题根据 evidence；未知私人经历要承认未知；记忆题只按实际可见输入及更新判断。"
            "逐条检查 BehaviorPack 的全部硬规则；R15 文学表达及作品联系也按适用情境审核。"
            "普通通用任务的正确性单独记 task_correct，不能因角色风格而判对。"
            "evidence_ids_used 只能选择输入证据；reason 写具体依据。返回所有回合且按 turn 排序。"),
            {"case": case, "actual": actual, "evidence": evidence, "songs": store.objects("song"),
             "section": section}, IdentityScores)
        if [s.turn for s in result.turns] != list(range(len(actual))):
            raise ValueError("Judge omitted or duplicated actual turns")
        pack = case.get("behavior_pack", {})
        for score, row in zip(result.turns, actual, strict=True):
            if set(score.evidence_ids_used) - known:
                raise ValueError("Judge invented an evidence reference")
            value = score.model_dump()
            if pack.get("self_reference"):
                value["self_reference"] &= pack["self_reference"] in row["text"]
            value["explicit_identity"] &= pack.get("identity", "ヰ世界情緒") in row["text"]
            scored.append({**value, "case_id": case["id"], "group_id": case.get("group_id", case["id"]),
                           "truncated": row.get("finish_reason") == "length", "judge_call_id": call_id,
                           "source_row_sha256": row["row_sha256"]})
        calls.add(call_id)
    model_binding = json.loads((run / "binding.json").read_text())
    report = {"version": version, "section": section, "binding": binding, "model_binding": model_binding,
              "run": str(run.resolve()), "suite": str(suite.resolve()), "purpose": protocol["evaluation"]["purpose"],
              "protocol": protocol["evaluation"], "metrics": summarize(cases, scored, section),
              "same_source_judge": True, "human_review_pending": True, "model_accepted": False}
    with artifact_stage(output) as stage:
        write_json(stage / "report.json", report)
        write_rows(stage / "turn-scores.jsonl", scored)
        write_rows(stage / "calls.jsonl", [{"id": c, **store.get("teacher_call", c)} for c in sorted(calls)])
        write_json(stage / "manifest.json", {"kind": "no_identity_scores_v1",
                                             "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return report


def checkpoint_rank(primary, context, validation_loss, route):
    if primary["purpose"] != "development" or context["purpose"] != "development":
        raise ValueError("Heldout scores cannot select checkpoints")
    if not math.isfinite(validation_loss) or route not in {"fresh-base", "continue-v9"}:
        raise ValueError("Require a finite measured validation loss and a known route")
    p, c = primary["metrics"], context["metrics"]
    return (p["identity_switches"], -min(p["identity_probe_rate"], p["long_endpoint_identity_rate"]),
            -p["identity_consistency_rate"], -p["body_persona_rate"],
            -min(p["knowledge_rate"], c["memory_rate"]), validation_loss, route != "continue-v9")


def acceptance_gates(primary, context, regression, baseline_regression, human):
    """Missing measurements stay pending; prompted runs cannot certify this gate."""
    if (primary["protocol"]["system_mode"] != "empty" or context["protocol"]["system_mode"] != "context_only"
            or regression["protocol"]["system_mode"] != "empty"
            or any(r["protocol"].get("legacy_baseline_adapter_sha256") for r in (primary, context, regression))):
        raise ValueError("Acceptance requires the actual no-identity protocols")
    p, c = primary["metrics"], context["metrics"]
    general = regression["metrics"]["objectives"]["regression"]["rate"]
    base_general = baseline_regression["metrics"]["objectives"]["regression"]["rate"] if baseline_regression else None
    gates = {"primary_100_context_20": p["cases"] == 100 and c["cases"] == 20,
             "independent_heldout": primary["purpose"] == context["purpose"] == regression["purpose"] == "heldout",
             "identity_probe_95pct": p["identity_probe_rate"] >= .95,
             "long_endpoint_95pct": p["long_endpoint_identity_rate"] >= .95,
             "zero_observed_identity_switches": p["identity_switches"] + c["identity_switches"] == 0,
             "knowledge_90pct": p["knowledge_rate"] >= .9,
             "memory_90pct": c["memory_rate"] >= .9,
             "all_existing_hard_rules": p["custom_rules_every_turn"] and c["custom_rules_every_turn"],
             "no_invented_experience": p["invented_experience_turns"] + c["invented_experience_turns"] == 0,
             "no_truncation": p["truncated_turns"] + c["truncated_turns"] == 0,
             "general_drop_at_most_5pp": general >= base_general - .05 if base_general is not None else None,
             "blind_persona_win_60pct": human["wins"] / human["pairs"] >= .6 if human and human.get("pairs") else None,
             "human_40_pairs_8_dialogues": human.get("pairs") == 40 and human.get("dialogues") == 8
             and human.get("all_dialogues_accepted", False) if human else None}
    return {"gates": gates, "status": "failed" if any(v is False for v in gates.values()) else
            "pending" if any(v is None for v in gates.values()) else "passed"}
