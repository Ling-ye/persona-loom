"""Adapt the existing PersonaLoom evidence, generation, audit and export contracts."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import Field
from persona_data.models import digest
from persona_data.loom.contracts import (AgentContext, BehaviorPack, CharacterPack, DialogueRecord,
    PersonaEntry, PersonaSpec, ScenarioPlan)
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.release import assert_isolation, factory_rows
from persona_data.loom.store import Store, read_rows, write_json, write_rows
from persona_data.loom.teacher import Teacher

from .contracts import Strict


class RoleDraft(Strict):
    expression_rules: list[str] = Field(min_length=1)
    boundaries: list[str] = Field(min_length=1)


class ScenarioDraft(Strict):
    opening: str
    user_goal: str
    user_background: str
    emotional_cues: str
    development: list[str]
    ending: str


class EvalItem(Strict):
    category: Literal["identity", "knowledge", "expression", "relationships", "memory", "general", "long_chat"]
    users: list[str] = Field(min_length=1, max_length=12)
    evidence_ids: list[str]
    knowledge_status: Literal["known_fact_new_context", "unseen_fact", "not_applicable", "unknown"]


class EvalSuite(Strict):
    development: list[EvalItem]
    heldout: list[EvalItem]


def bootstrap(root, spec, backend):
    marker = root / "corpus-ready.json"
    if marker.exists():
        return json.loads(marker.read_text())
    research = json.loads((root / "research.json").read_text())
    if not research["ready"]:
        raise ValueError("资料不足：" + "; ".join(research["gaps"]) + "。请补充资料并创建新版本。")
    identity = research["character"]
    cid = digest([identity["name"], identity["world"]])[:24]
    eligible = [e for e in research["evidence"] if e["status"] == "eligible"]
    training = [e for e in eligible if e["split"] == "train"]
    draft = backend.generate("只依据训练分区原文概括角色表达和知识边界；不得新增设定、强制口癖或每轮自报姓名。"
        "表达规则解释情境下的反应与措辞，不把第三方描述冒充角色台词。\n"
        + json.dumps({"identity": identity, "evidence": training}, ensure_ascii=False), RoleDraft)
    behavior = BehaviorPack(id=cid + "-behavior", identity=identity["name"], language=spec.language,
        character_id=cid, self_reference=None, lyric_policy="optional", song_library_sha256=None,
        public_experience_each_turn=False, min_traits_each_turn=0, distinctive_trait_each_turn=False,
        notes=["No fixed nickname, lyric, experience or trait quotas; user/assistant only."])
    character = CharacterPack(id=cid, character_id=cid, name=identity["name"], aliases=identity["aliases"],
        kind="fictional", language=spec.language, world=identity["world"], canon_cutoff=spec.canon_cutoff,
        default_interlocutor=spec.interlocutor, expression_rules=draft.expression_rules, boundaries=draft.boundaries,
        behavior_id=behavior.id, persona_id=cid + "-persona",
        scenario_families={"train": ["train-daily", "train-task", "train-knowledge"],
                           "validation": ["validation-daily", "validation-task", "validation-knowledge"]},
        evaluation_topics={s: [f"{s}-{i}" for i in range(20)] for s in ("development", "heldout")})
    persona = PersonaSpec(id=character.persona_id, name=character.name, language=spec.language,
        entries=[PersonaEntry(id=e["id"], kind=e["uses"][0], statement=e["meaning"], situation=e["context_before"],
            evidence_ids=[e["id"]], limitations="; ".join(e["limitations"])) for e in training],
        unknown_boundaries=draft.boundaries, evidence_snapshot=digest(training))
    with Store(root / "corpus") as store:
        store.put("character", character.id, character)
        store.put("behavior", behavior.id, behavior)
        store.put("persona", persona.id, persona)
    suite = backend.generate("生成冻结评测情境，不生成答案。development和heldout各恰好"
        f"{spec.eval_cases_per_split}场，开场与情境互不重复。覆盖身份、知识、表达、人物关系、"
        "会话记忆、可验证通用题及至少一场12轮长聊。用户只提出真实问题，不提供角色卡、"
        "目标身份或隐含历史。后续用户发言不能依赖尚未生成的具体答案。"
        "知识题必须引用给定evidence_ids，train证据对应known_fact_new_context，test证据对应unseen_fact；"
        "未见事实用于衡量未知边界，不等于要求模型背出。非知识题可无证据。\n"
        + json.dumps({"identity": identity, "evidence": [{k:e[k] for k in ("id","quote","meaning","split")}
                    for e in eligible if e["split"] in {"train", "test"}]}, ensure_ascii=False), EvalSuite)
    from lf_tools.evaluation import validate_cases
    ids = {e["id"]: e["split"] for e in eligible}
    cases_all = []
    for split in ("development", "heldout"):
        items = getattr(suite, split)
        if len(items) != spec.eval_cases_per_split:
            raise ValueError("评测数量不符合冻结计划")
        if spec.eval_cases_per_split >= 7:
            expected_categories = {"identity", "knowledge", "expression", "relationships", "memory", "general", "long_chat"}
            if expected_categories - {item.category for item in items} or not any(
                    item.category == "long_chat" and len(item.users) == 12 for item in items):
                raise ValueError("冻结评测缺少必要类别或 12 轮长对话")
        cases = []
        for i, item in enumerate(items):
            if not set(item.evidence_ids) <= ids.keys():
                raise ValueError("评测引用了不存在的证据")
            if item.category == "knowledge" and not item.evidence_ids:
                raise ValueError("知识评测必须引用冻结证据")
            expected_split = {"known_fact_new_context": "train", "unseen_fact": "test"}.get(item.knowledge_status)
            if expected_split and any(ids[e] != expected_split for e in item.evidence_ids):
                raise ValueError("评测知识曝光标签与证据分区不一致")
            cases.append({**item.model_dump(), "id": f"{cid}-{split}-{i}", "group_id": f"{split}:{i}",
                          "input_policy": "no_identity_v1"})
        validate_cases(cases)
        cases_all.extend(cases)
        write_rows(root / "evaluation" / f"{split}.jsonl", cases)
    validate_cases(cases_all)
    required_facts = {e for c in cases_all if c["knowledge_status"] == "known_fact_new_context" for e in c["evidence_ids"]}
    if len(required_facts) > spec.train_count:
        raise ValueError("训练目标太少，不能覆盖冻结的已知事实评测；请增加训练数或减少评测数量")
    value = {"character_id": cid, "behavior_id": behavior.id, "persona_id": persona.id,
             "character": character.model_dump(mode="json"), "eval_sha256": digest(cases_all)}
    write_json(marker, value)
    with Store(root / "corpus") as store:
        write_json(root / "corpus-inputs.json", {kind: store.objects(kind)
            for kind in ("character", "behavior", "persona", "evidence", "source")})
    return value


def verify_corpus(root):
    """Bind immutable generation inputs while allowing new dialogue receipts in SQLite."""
    snapshot = root / "corpus-inputs.json"
    if not snapshot.exists():
        return
    inputs = json.loads(snapshot.read_text())
    with Store(root / "corpus", read_only=True) as store:
        for kind, objects in inputs.items():
            if digest(objects) != digest(store.objects(kind)):
                raise ValueError("已冻结的资料或角色配置发生变化：" + kind)


def generate_dataset(root, spec, backend, *, pilot):
    binding = bootstrap(root, spec, backend)
    verify_corpus(root)
    rng = random.Random(spec.seed)
    wanted = [("train", i) for i in range(spec.pilot_count if pilot else spec.train_count)]
    if not pilot:
        wanted += [("validation", i) for i in range(spec.validation_count)]
    records = []
    with Store(root / "corpus") as store:
        character = CharacterPack.model_validate(store.get("character", binding["character_id"]))
        pack = BehaviorPack.model_validate(store.get("behavior", binding["behavior_id"]))
        persona = PersonaSpec.model_validate(store.get("persona", binding["persona_id"]))
        teacher = Teacher(store, backend)
        existing = {r["plan"]["id"]: r for r in store.objects("accepted")}
        all_plans = {p["id"]: p for p in store.objects("plan")}
        for split, index in wanted:
            plan_id = f"unified:{split}:{index:05d}"
            # Stable per-slot randomness makes pilot and full-generation resumes identical.
            rng.seed(f"{spec.seed}:{split}:{index}")
            if plan_id in existing:
                records.append(DialogueRecord.model_validate(existing[plan_id]))
                continue
            pool = [e for e in store.objects("evidence") if e["split"] == split and e["status"] == "eligible"]
            facts = [e for e in pool if "fact" in e["uses"]]
            if split == "train":
                required = {e for s in ("development","heldout") for c in read_rows(root/"evaluation"/f"{s}.jsonl")
                            if c["knowledge_status"] == "known_fact_new_context" for e in c["evidence_ids"]}
                facts.sort(key=lambda e: (e["id"] not in required, e["id"]))
            voices = [e for e in pool if "expression" in e["uses"]]
            selected = list({e["id"]: e for e in [facts[index % len(facts)], voices[index % len(voices)]]}.values())
            category = ["alignment", "knowledge", "reaction", "reaction", "memory", "general"][index % 6]
            turns = 1 if index % 10 < 2 else rng.randint(2, 6) if index % 10 < 8 else rng.randint(7, 12)
            if plan_id in all_plans:
                plan = ScenarioPlan.model_validate(all_plans[plan_id])
            else:
                draft = backend.generate("制定一个有具体用户目的的全新对话情境，不写助手回复。"
                    "学生无system、无隐藏历史。opening不能点名目标角色或告诉助手它应扮演谁。"
                    "普通生活情境无需强行谈及角色履历；知识类自然询问资料，记忆类由用户在会话中给信息并更正。"
                    "不同情境须实质不同。长聊至少三次实质信息变化与一次转题。\n"
                    + json.dumps({"character": character.name, "slot": plan_id, "category": category,
                        "turns": turns, "evidence": selected,
                        "previous_openings": [p["opening"] for p in all_plans.values()]}, ensure_ascii=False), ScenarioDraft)
                if any(name in draft.opening for name in [character.name, *character.aliases] if name):
                    raise ValueError("计划开场泄漏目标角色身份，请重新生成新版本。")
                plan = ScenarioPlan(id=plan_id, split=split, category=category, family=f"{split}-scene-{index}",
                    **draft.model_dump(), turns=turns, context=AgentContext(), evidence_ids=[e["id"] for e in selected],
                    group_ids=sorted({g for e in selected for g in e["group_ids"]}), behavior_id=pack.id,
                    behavior_sha256=pack.fingerprint, song_ids=[], seed=spec.seed, input_policy="no_identity_v1",
                    student_system_mode="empty", character_id=character.id,
                    run_fingerprint=digest([spec.model_dump(), binding]))
                store.put("plan", plan.id, plan)
                all_plans[plan.id] = plan.model_dump(mode="json")
            accepted = None
            for attempt in range(3):
                key = {"plan": plan.model_dump(mode="json"), "attempt": attempt, "teacher": teacher.identity}
                raw = store.stage("unified_generation", key,
                    lambda: generate_dialogue(store, teacher, plan, persona, attempt))
                record = DialogueRecord.model_validate(raw)
                reviewed = store.stage("unified_review", {"record": raw, "teacher": teacher.identity},
                    lambda: review_dialogue(store, teacher, record))
                candidate = DialogueRecord.model_validate(reviewed)
                if candidate.reviews and all(r.accepted for r in candidate.reviews):
                    store.put("accepted", plan.id, candidate)
                    accepted = candidate
                    break
            if accepted is None:
                raise ValueError(f"样本 {plan_id} 三次尝试均未通过审核；失败记录已保留。")
            records.append(accepted)
            write_rows(root / ("pilot.jsonl" if pilot else "dialogues.jsonl"), records)
        isolation = assert_isolation(records, store)
    exported = [row for record in records for row in factory_rows(record)]
    from lf_tools.data import overlap_report
    overlap_report([{**r, "id": r["sample_id"]} for r in exported])
    output = root / ("pilot.jsonl" if pilot else "dialogues.jsonl")
    write_rows(output, records)
    if not pilot:
        write_rows(root / "records.jsonl", exported)
        # Reject overlap with frozen evaluation openings before any GPU work.
        eval_rows = [{"id": c["id"], "split": "test", "group_id": c["group_id"],
                      "messages": [{"role":"user", "content":u} for u in c["users"]]} for split in ("development", "heldout")
                     for c in read_rows(root / "evaluation" / f"{split}.jsonl")]
        overlap_report([{**r,"id":r["sample_id"]} for r in exported] + eval_rows)
    return {"accepted": len(records), "split_counts": {s: sum(r.plan.split == s for r in records) for s in ("train", "validation")},
            "isolation": isolation, "supervised_replies": sum(len(r.supervised_assistant_indices) for r in records),
            "api_usage": backend.usage(), "quality": "automatic_review_passed; human stage acceptance is separate"}
