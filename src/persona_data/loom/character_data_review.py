"""Delegated data audits use fresh calls, without editorial history or earlier verdicts."""
from collections import Counter
from typing import Literal

from pydantic import Field

from ..models import StrictModel, digest
from .character import character_for, teacher_context, voice_dossier
from .character_authorization import authorization_at
from .character_prompts import FUNCTIONAL_TASK_POLICY
from .contracts import ScenarioPlan
from .execution import run_workers


class DataTurn(StrictModel):
    assistant_index: int
    facts: bool
    relationship: bool
    behavior: bool
    memory: bool
    expression: bool
    reason: str = Field(min_length=1)


class DataJudgment(StrictModel):
    accepted: bool
    reason: str = Field(min_length=1)
    voice: Literal["supported", "neutral_task", "generic", "caricature"]
    functional_only: bool
    turns: list[DataTurn]


class BlindJudgment(StrictModel):
    winner: Literal["A", "B", "tie", "neither"]
    reason: str = Field(min_length=1)
    A_qualified: bool
    B_qualified: bool


def audit_input(store, character, record):
    markers = sorted({character.name, *character.aliases, character.default_interlocutor}, key=len, reverse=True)
    def mask(text):
        for marker in markers:
            text = text.replace(marker, "")
        return text
    return {"messages": record["messages"],
            "style_view": [{**m, "content": mask(m["content"])} for m in record["messages"]],
            "evidence": [store.get("evidence", e) for e in record["plan"]["evidence_ids"]],
            "voice_profile": voice_dossier(store, character),
            "category": record["plan"]["category"], "scene_mode": record["plan"].get("scene_mode"),
            "interlocutor": record["plan"].get("interlocutor"),
            "synthetic_actions_are_not_canon": True}


def audit_instruction(character):
    return (teacher_context(character) + "你在执行用户委托的数据准入审核，非人工盲评，非模型效果评测。"
        "仅依据实际历史与证据，逐回合审核事实、知情范围、关系称呼、行为、记忆和表达。"
        "每条完整回复均需包含博士，但明确陌生人不得被称为博士，不能编造博士在场。"
        "只从去姓名/称呼的style_view判断人物感，完整messages用于语法、事实和关系检查。"
        "人物感需具体联系原文中的关系、触动点与反应选择；普通助手的复述、认可、建议并不充分。"
        "看整段自然变化，不强求每轮鲜明。" + FUNCTIONAL_TASK_POLICY +
        "表达自然且不违和的功能短答可expression=true。"
        "generic或caricature、虚构事实/既有共同经历、关系错误、时间越界、多轮漂移均不合格。"
        "长对话检查信息和目标是否有自然进展；重复同一玩笑、动作或空泛假设来凑轮数不合格。"
        "模拟的即时动作不是原作事实。不要因有台词相似而把表达证据当事实依据。"
        "assistant_index从0递增覆盖所有角色回合，给出具体理由，accepted与逐轮判断一致。")


def validate_judgment(result, record):
    if [r.assistant_index for r in result.turns] != list(range(record["plan"]["turns"])):
        raise ValueError("Delegated review did not cover every assistant turn")
    qualified = (all(all(getattr(r, key) for key in ("facts", "relationship", "behavior", "memory", "expression"))
                     for r in result.turns) and result.voice in {"supported", "neutral_task"})
    if result.voice == "neutral_task" and not result.functional_only:
        qualified = False
    if result.accepted and not qualified:
        raise ValueError("Delegated review contradicted its own decisions")


def audit_record(store, teacher, recipe, record, authorization_id, *, audit_round="admission"):
    """One fresh review inside the existing slot worker, before immutable acceptance."""
    authorization_at(store, recipe, authorization_id, "data_admission")
    if getattr(teacher, "efficiency", None) and audit_round == "admission":
        from .efficient_review import admission_from_unified
        return admission_from_unified(store, teacher, recipe, record, authorization_id, audit_round)
    character = character_for(store, recipe=recipe)
    inputs = {**audit_input(store, character, record), "audit_round": audit_round}
    result, call, prompt_hash = teacher.call("character_delegated_admission_v1", audit_instruction(character),
                                            inputs, DataJudgment)
    validate_judgment(result, record)
    receipt = {"record_id": record["id"], "record_sha256": digest(record),
               "recipe_sha256": digest(recipe.model_dump(mode="json")), "character_sha256": character.fingerprint,
               "reviewer": "agent", "authorization_id": authorization_id, "scope": "data_admission",
               "call_id": call, "prompt_sha256": prompt_hash, "input_sha256": digest(inputs),
               "teacher": teacher.identity, "independent_model": False, "human_review": False,
               "audit_round": audit_round, **result.model_dump()}
    store.put("character_data_review", digest(receipt), receipt)
    return receipt


def audit_records(store, teacher, recipe, records, authorization_id, *, audit_round="admission"):
    authorization_at(store, recipe, authorization_id, "data_admission")
    by_plan = {r["plan"]["id"]: r for r in records}
    plans = [ScenarioPlan.model_validate(r["plan"]) for r in records]

    def worker(s, t, plan, counter):
        receipt = audit_record(s, t, recipe, by_plan[plan.id], authorization_id, audit_round=audit_round)
        return {"status": "accepted" if receipt["accepted"] else "rejected", "review_id": digest(receipt)}

    existing = {r["record_id"]: r for r in store.objects("character_data_review")
                if r["authorization_id"] == authorization_id and r.get("audit_round") == audit_round}
    pending = [p for p in plans if by_plan[p.id]["id"] not in existing]
    if pending:
        run_workers(store, teacher, recipe, pending, None, worker, concurrency=3, max_inflight=3, resume=True)
    result = {r["record_id"]: r for r in store.objects("character_data_review")
              if r["authorization_id"] == authorization_id and r.get("audit_round") == audit_round}
    for record in records:
        review = result.get(record["id"])
        if not review or review["record_sha256"] != digest(record):
            raise ValueError("Delegated audit incomplete or stale")
    return [result[r["id"]] for r in records]


def first_pass_report(store, recipe, records):
    plan_ids = {r["plan"]["id"] for r in records}
    outcomes = [o for o in store.objects("attempt_outcome") if o["recipe_id"] == recipe.id and o["plan_id"] in plan_ids]
    repairs = {r["target_record_id"] for r in store.objects("suffix_repair")}
    first = {o["plan_id"] for o in outcomes if o["attempt"] == 0 and o["status"] == "accepted"
             and o["record_id"] not in repairs}
    decisions = [r for r in store.objects("character_data_review") if r["record_id"] in {x["id"] for x in records}
                 and r.get("audit_round") == "admission"]
    return {"dialogues": len(records), "first_pass": sum(r["plan"]["id"] in first for r in records),
            "semantic_attempts": len(outcomes),
            "voice_results": dict(Counter(r["voice"] for r in decisions)),
            "rejection_types": dict(Counter(reason.split(":", 2)[0] for o in outcomes if o["status"] == "rejected"
                                             for reason in o.get("reasons", []))),
            "technical_retries": sum(o["recipe_id"] == recipe.id and o.get("plan_id") in plan_ids
                                     for o in store.objects("technical_failure")),
            "rejections": [o for o in outcomes if o["status"] == "rejected"]}
