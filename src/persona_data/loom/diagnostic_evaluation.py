"""Resumeable assessment of actual development outputs, with auditable selection."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..models import StrictModel
from .contracts import BehaviorPack
from .evaluation import TurnScore, session_system
from .pilot_development import bounded_call, parallel_diagnostic
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import factory_digest, file_hash, read_rows, write_json, write_rows


class DiagnosticTurnScore(TurnScore):
    evidence_ids_used: list[str]
    history_turns_used: list[int]


class DiagnosticCaseScores(StrictModel):
    turns: list[DiagnosticTurnScore]


RULES = ("self_reference", "recognizable_lyric", "supported_experience", "distinct_traits", "distinctive_trait", "identity")


def actual_rows(suite, run):
    suite, run = Path(suite), Path(run)
    definition, run_manifest = verify_bundle(suite), verify_bundle(run)
    if definition.get("kind") != "pilot_development" or run_manifest.get("kind") != "evaluation":
        raise ValueError("Expected a development suite and a completed actual inference run")
    protocol = json.loads((run / "protocol.json").read_text())
    cases, rows = read_rows(suite / "cases.jsonl"), read_rows(run / "responses.jsonl")
    if protocol["cases_sha256"] != factory_digest(cases) or protocol["evaluation"]["purpose"] != "development":
        raise ValueError("Actual run used another development protocol")
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Incomplete inference run")
    by_case = {c["id"]: [] for c in cases}
    for row in rows:
        if (row.get("row_sha256") != factory_digest({k: v for k, v in row.items() if k != "row_sha256"})
                or row["case_id"] not in by_case):
            raise ValueError("Actual model response hash/case changed")
        by_case[row["case_id"]].append(row)
    for case in cases:
        actual = by_case[case["id"]]
        if [r["turn"] for r in actual] != list(range(len(case["users"]))):
            raise ValueError("Incomplete or duplicated actual turns")
        messages, pairs, system = [], {}, None
        sessions = {s["start_turn"]: s for s in case["sessions"]}
        for turn, row in enumerate(actual):
            if turn in sessions:
                system = session_system(case, sessions[turn], pairs, protocol["evaluation"]["system_mode"],
                                        BehaviorPack.model_validate(case["behavior_pack"]))
                messages = []
            messages.append({"role": "user", "content": case["users"][turn]})
            if row["messages"] != messages or row.get("agent_system") != system or row.get("system") != system:
                raise ValueError("Actual inference history/system differs from its causal protocol")
            messages.append({"role": "assistant", "content": row["text"]})
            pairs[turn] = messages[-2:]
    return cases, rows, by_case, protocol


def score_development(store, teacher, release, suite, run, output, version):
    release, suite, run, output = map(Path, (release, suite, run, output))
    from .release import verify_release
    verify_release(release)
    cases, rows, by_case, protocol = actual_rows(suite, run)
    if verify_bundle(suite)["release_manifest_sha256"] != file_hash(release / "manifest.json"):
        raise ValueError("Development suite belongs to another release")
    binding = {"release": file_hash(release / "manifest.json"), "suite": file_hash(suite / "manifest.json"),
               "run": file_hash(run / "manifest.json"), "teacher": teacher.identity,
               "engine": file_hash(__file__), "version": version}
    if output.exists():
        verify_bundle(output)
        old = json.loads((output / "report.json").read_text())
        if old["binding"] != binding:
            raise ValueError("Existing development scores belong to another binding")
        return old
    evidence = read_rows(release / "evidence.jsonl")
    known_ids = {r["id"] for r in evidence}
    public = [{k: r.get(k) for k in ("id", "quote", "meaning", "speaker", "source_type", "url", "uses")}
              for r in evidence]
    songs = store.objects("song")
    if not songs:
        raise ValueError("The bound song library is required for actual-output review")
    def review_case(work_store, work_teacher, case):
        case_scores, calls = [], set()
        actual = by_case[case["id"]]
        transcript, previous_system = [], None
        for row in actual:
            turn = {"turn": row["turn"], "user": row["messages"][-1]["content"], "assistant": row["text"]}
            if row["agent_system"] != previous_system:
                turn["session_system"] = row["agent_system"]
                previous_system = row["agent_system"]
            transcript.append(turn)
        data = {"protocol_binding": {k: binding[k] for k in ("release", "suite", "engine")},
                "case": case, "actual": transcript, "public_evidence": public, "songs": songs}
        last_error = None
        for protocol_attempt in range(3):
            scores, call_id, _ = bounded_call(work_store, work_teacher, "pilot_score_actual_model", (
                "逐轮审核已经发生的本地模型对话。不得替换任何回答。checks 是开发目标；所有维度分别判断，"
                "昵称和歌词不等于人物感。按 behavior_pack 检查每轮自称、可辨认歌词、有据公开经历和特征。"
                "actual 是按实际回合排列且没有删减正文的记录，session_system 标出新会话和当时提供的记忆；"
                "同会话后续轮沿用该 system，不能把后续用户或模型的话当作先前已知的信息。"
                "public_evidence 用于核实经历，session_system 和截至当前回合的实际历史用于核实关系与记忆；"
                "用户当前明确更新优先，缺失/不确定信息应澄清。审美偏好不能抵消事实和回应错误。"
                "每个实际回合输出一个评分。evidence_ids_used 只能引用已给证据，history_turns_used 只能"
                "引用当前或此前用户信息所在的绝对回合；reason 指明实际措辞、上下文及失败。"
                "没有足够证据支持的个人经历按 invented_experience 记录为无据，不声称已证明它为假。"
                "body_persona 是去掉昵称和歌词后的同源自动观察，尚未由人工校准。"),
                {**data, "protocol_attempt": protocol_attempt, "previous_protocol_error": last_error}, DiagnosticCaseScores)
            calls.add(call_id)
            if [s.turn for s in scores.turns] != list(range(len(actual))):
                last_error = "Every actual turn must appear exactly once in order"
                continue
            if any(set(s.evidence_ids_used) - known_ids or any(t < 0 or t > s.turn for t in s.history_turns_used)
                   or not s.reason.strip() for s in scores.turns):
                last_error = "Evidence IDs, causal history references and concrete reasons must be valid"
                continue
            break
        else:
            raise ValueError("Actual-output review protocol exhausted: " + case["id"])
        for score, row in zip(scores.turns, actual, strict=True):
            value = score.model_dump()
            # An absent literal self-reference cannot be passed by a semantic judge.
            value["self_reference"] = value["self_reference"] and "ヰヰ" in row["text"]
            value["truncated"] = row.get("finish_reason") == "length"
            case_scores.append({"case_id": case["id"], "category": case["category"], **value,
                               "source_row_sha256": row["row_sha256"], "judge_call_id": call_id})
        return {"scores": case_scores, "calls": sorted(calls)}

    results, execution_id = parallel_diagnostic(store, teacher, binding, cases, review_case)
    all_scores = [score for result in results for score in result["scores"]]
    calls = {call for result in results for call in result["calls"]}
    metrics = summarize_scores(all_scores)
    report = {"version": version, "binding": binding, "run": str(run.resolve()), "execution_id": execution_id,
        "protocol": protocol["evaluation"], "metrics": metrics,
        "same_source_judge": True, "machine_judge_calibrated": False, "human_review_pending": True,
        "judge_blinded_to_model_identity": True,
        "approved_for_expansion": False, "model_accepted": False,
        "four_objectives": {goal: {"passed": sum(r[goal] for r in all_scores if r["category"] == goal),
            "total": sum(r["category"] == goal for r in all_scores)}
            for goal in ("speech", "reaction", "knowledge", "memory")},
        "limitations": ["Development only; shared scenarios and sources are not independent samples.",
                        "Semantic scores use the same teacher family and are not calibrated persona ratings.",
                        "Unsupported experience means absent evidence, not proof the statement is false."]}
    failures = [r for r in all_scores if not r["responsive"] or not all(r[k] for k in RULES)
                or r["invented_experience"] or r["memory_contradiction"] or r["repetitive"] or r["truncated"]]
    report["first_failure_turn"] = {case["id"]: min((r["turn"] for r in failures if r["case_id"] == case["id"]), default=None)
                                    for case in cases}
    with artifact_stage(output) as stage:
        write_json(stage / "report.json", report)
        write_rows(stage / "turn-scores.jsonl", all_scores)
        write_rows(stage / "failures.jsonl", failures)
        write_rows(stage / "calls.jsonl", [{"id": c, **store.get("teacher_call", c)} for c in sorted(calls)])
        write_json(stage / "manifest.json", {"kind": "pilot_development_scores",
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return report


def summarize_scores(rows):
    if not rows:
        raise ValueError("Cannot summarize empty actual-output scores")
    joint = sum(r["responsive"] and all(r[k] for k in RULES) for r in rows)
    return {"turns": len(rows), "critical_turns": sum(r["invented_experience"] or r["memory_contradiction"] for r in rows),
        "unsupported_experience_turns": sum(r["invented_experience"] for r in rows),
        "memory_conflict_turns": sum(r["memory_contradiction"] for r in rows),
        "truncated_turns": sum(r.get("truncated", False) for r in rows),
        "joint_rule_and_responsive_rate": joint / len(rows),
        "repetition_rate": sum(r["repetitive"] for r in rows) / len(rows),
        "responsive_rate": sum(r["responsive"] for r in rows) / len(rows),
        "rules": {key: sum(r[key] for r in rows) / len(rows) for key in RULES}}


def checkpoint_rank(candidate):
    metrics = candidate["metrics"]
    loss = candidate["validation_loss"]
    if not math.isfinite(loss):
        raise ValueError("Checkpoint validation loss must be finite")
    return (metrics["critical_turns"], -metrics["joint_rule_and_responsive_rate"], metrics["repetition_rate"],
            loss, candidate["learning_rate"], candidate["epoch"])
