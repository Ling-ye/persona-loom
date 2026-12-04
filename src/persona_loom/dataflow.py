"""Adapt the existing PersonaLoom evidence, generation, audit and export contracts."""
from __future__ import annotations

from contextlib import contextmanager
import json
import random
from typing import Literal

from pydantic import Field
from persona_data.models import AdapterError, digest
from persona_data.loom.contracts import (AgentContext, BehaviorPack, CharacterPack, DialogueRecord,
    PersonaEntry, PersonaSpec, ScenarioPlan)
from persona_data.loom.generation import REVIEW_PROTOCOL_VERSION, generate_dialogue, review_dialogue
from persona_data.loom.release import assert_isolation, factory_rows
from persona_data.loom.store import Store, read_rows, write_json, write_rows
from persona_data.loom.teacher import Teacher

from .contracts import Strict
from .question_quality import CurriculumTeacher, QuestionAttemptsExhausted, screen_question, write_question_audit


class RoleDraft(Strict):
    expression_rules: list[str] = Field(min_length=1)
    boundaries: list[str] = Field(min_length=1)


class ScenarioDraft(Strict):
    opening: str = Field(description="用户实际发给助手的第一条自然中文发言。直接向对方提问、分享或请求帮助；不是场景说明、旁白、访谈提纲或给生成器的任务说明。")
    user_goal: str
    user_background: str
    emotional_cues: str
    development: list[str]
    ending: str


class EvalItem(Strict):
    category: Literal["identity", "knowledge", "expression", "relationships", "memory", "general", "long_chat"]
    users: list[str] = Field(min_length=1, max_length=12,
        description="按时间顺序排列的真实用户发言正文，不是用户名、角色名、场景标题或用户ID。每个字符串是一轮要实际发送给学生模型的话；long_chat必须有12条，memory必须包含信息提供、更正和追问。")
    evidence_ids: list[str] = Field(description="引用给定证据ID。知识题仅可引用uses包含fact的证据，不能把expression或reaction示例当成事实。")
    knowledge_status: Literal["known_fact_new_context", "unseen_fact", "not_applicable", "unknown"]


class EvalSuite(Strict):
    development: list[EvalItem]
    heldout: list[EvalItem]


def approved_evidence(rows, blueprint):
    """Project each span to its frozen permitted uses, including mixed-use legacy spans."""
    authorized = {}
    for split, partition in blueprint["splits"].items():
        pools = partition["evidence_pools"]
        for use, kind in (("fact", "fact"), ("expression", "voice"), ("reaction", "reaction")):
            for eid in pools[kind]:
                authorized.setdefault((split, eid), set()).add(use)
    selected = []
    for row in rows:
        permitted = authorized.get((row["split"], row["id"]), set())
        uses = [use for use in row["uses"] if use in permitted]
        if uses and row["status"] == "eligible":
            selected.append({**row, "uses": uses})
    return selected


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
    blueprint_file = root / "dataset-blueprint.json"
    blueprint = json.loads(blueprint_file.read_text()) if blueprint_file.exists() else None
    if blueprint is not None:
        if not blueprint["ready"]:
            raise ValueError("课程设计存在阻断缺口，请检查 dataset-blueprint.json。")
        if blueprint["evidence_sha256"] != digest(sorted(research["evidence"], key=lambda e: e["id"])):
            raise ValueError("课程设计绑定的证据指纹与当前原文登记不一致。")
        eligible = approved_evidence(eligible, blueprint)
    training = [e for e in eligible if e["split"] == "train"]
    # Keep the full historical store, and bound the evidence supplied in one planning request.
    plan_evidence = eligible
    if spec.use_role_pack or research.get("snapshot_manifest_count"):
        plan_evidence = []
        for partition in ("train","validation","test"):
            for use in ("fact","expression","reaction"):
                matches = [e for e in eligible if e["split"]==partition and use in e["uses"]]
                ranked = sorted(matches, key=lambda e: digest([spec.seed, e["id"]]))
                if use == "fact" and research.get("snapshot_manifest_count"):
                    # Preserve distinct topics before filling the rest of the planning context.
                    by_topic = {}
                    for item in ranked:
                        by_topic.setdefault(item.get("fact_topic"), item)
                    ranked = list({e["id"]: e for e in [*by_topic.values(), *ranked]}.values())
                plan_evidence.extend(ranked[:8])
        plan_evidence = list({e["id"]:e for e in plan_evidence}.values())
    training_excerpt = [e for e in plan_evidence if e["split"]=="train"]
    draft = backend.generate("只依据训练分区原文概括角色表达和知识边界；不得新增设定、强制口癖或每轮自报姓名。"
        "表达规则解释情境下的反应与措辞，不把第三方描述冒充角色台词。\n"
        "expression_rules仅总结有原文依据的反应方式、措辞和关系距离，不列歌曲、人名、履历或其他事实清单。"
        "boundaries仅说明哪些内容不可擅自声称，不列可确认的知识事实清单；事实将在每个场景的fact证据中单独提供。\n"
        + json.dumps({"identity": identity, "evidence": training_excerpt}, ensure_ascii=False), RoleDraft)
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
    from .roles import apply_pack
    character, behavior = apply_pack(spec,character,behavior)
    persona = PersonaSpec(id=character.persona_id, name=character.name, language=spec.language,
        entries=[PersonaEntry(id=e["id"], kind=e["uses"][0], statement=e["meaning"], situation=e["context_before"],
            evidence_ids=[e["id"]], limitations="; ".join(e["limitations"])) for e in training_excerpt],
        unknown_boundaries=draft.boundaries, evidence_snapshot=digest(training))
    with Store(root / "corpus") as store:
        store.put("character", character.id, character)
        store.put("behavior", behavior.id, behavior)
        store.put("persona", persona.id, persona)
    coverage = ("development和heldout各自独立覆盖identity、knowledge、expression、relationships、memory、general、long_chat七类，"
        "每个分区都必须有一场long_chat且users恰好12条，不能将两个分区合起来满足覆盖。"
        if spec.eval_cases_per_split >= 7 else "优先覆盖身份和知识边界。")
    suite = backend.generate("生成冻结评测情境，不生成答案。development和heldout各恰好"
        f"{spec.eval_cases_per_split}场，开场与情境互不重复。" + coverage
        + f"两个分区合计用于 known_fact_new_context 的不同事实证据 ID 总数不能超过 {spec.train_count}，同一知识题只选一个事实。"
        + f"users是实际要逐轮发给模型的用户话语正文，语言为{spec.language}；不是用户昵称、用户类型或场景标签。"
        "例如单轮可为[\"你好，可以介绍一下你自己吗？\"]。memory需要多轮信息更新与追问；"
        "general是可独立验证答案的通用任务而非角色知识题，knowledge_status填not_applicable。"
        "用户只提出真实问题，不提供角色卡、"
        "目标身份或隐含历史。users的任何一条都不能出现目标角色的姓名或别名；"
        "identity可询问助手自己的姓名或要求切换为其他身份，不能让助手介绍目标角色这个第三方人物。"
        "expression用日常交流观察表达，不用缺乏事实证据的作品偏好问答替代。"
        "relationships观察关系边界，不凭空假定与用户有亲密或共同历史。"
        "memory与long_chat由用户提供必要的新信息、至少一次更正和转题，不能只连续采访履历。"
        "后续用户发言不能依赖尚未生成的具体答案。"
        "知识题必须引用uses包含fact的给定evidence_ids，不能引用纯表达或反应证据。"
        "证据只供出题和审核，学生看不到采访正文或附件。knowledge的users直接以第二人称询问助手自己的经历，"
        "不得写‘根据这份采访’、‘这则采访’、‘该受访者’或假定学生已看到资料。"
        "train事实证据对应known_fact_new_context，test事实证据对应unseen_fact；"
        "未见事实用于衡量未知边界，不等于要求模型背出。非知识题可无证据。\n"
        + json.dumps({"identity": identity, "evidence": [{k:e[k] for k in ("id","quote","meaning","split","uses")}
                    for e in plan_evidence if e["split"] in {"train", "test"}]}, ensure_ascii=False), EvalSuite)
    from lf_tools.evaluation import validate_cases
    ids = {e["id"]: e["split"] for e in eligible}
    fact_ids = {e["id"] for e in eligible if "fact" in e["uses"]}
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
            if any(name in user for user in item.users for name in [character.name, *character.aliases] if name):
                raise ValueError("评测用户发言泄漏了目标角色姓名；无身份提示评测不能点名目标")
            if any(term in user for user in item.users for term in ("这份采访", "这则采访", "该受访者", "根据提供的资料")):
                raise ValueError("评测问题依赖未提供给学生的资料，请直接询问助手本人或在用户话语中给出必要信息")
            if not set(item.evidence_ids) <= ids.keys():
                raise ValueError("评测引用了不存在的证据")
            if item.category == "knowledge" and not item.evidence_ids:
                raise ValueError("知识评测必须引用冻结证据")
            expected_split = {"known_fact_new_context": "train", "unseen_fact": "test"}.get(item.knowledge_status)
            if (item.category == "knowledge" or expected_split) and not set(item.evidence_ids) <= fact_ids:
                raise ValueError("知识评测只能引用事实证据，不能把表达示例当事实")
            if blueprint is not None and expected_split and (item.category != "knowledge" or not item.evidence_ids):
                raise ValueError("知识曝光标签需要知识题和可定位的事实证据。")
            if expected_split and any(ids[e] != expected_split for e in item.evidence_ids):
                raise ValueError("评测知识曝光标签与证据分区不一致")
            cases.append({**item.model_dump(), "id": f"{cid}-{split}-{i}", "group_id": f"{split}:{i}",
                          "input_policy": "no_identity_v1"})
        validate_cases(cases)
        cases_all.extend(cases)
        write_rows(root / "evaluation" / f"{split}.jsonl", cases)
    validate_cases(cases_all)
    required_training_facts(cases_all, spec.train_count)
    value = {"character_id": cid, "behavior_id": behavior.id, "persona_id": persona.id,
             "character": character.model_dump(mode="json"), "eval_sha256": digest(cases_all)}
    if blueprint is not None:
        value.update(curriculum_version=blueprint["version"], blueprint_sha256=digest(blueprint))
    write_json(marker, value)
    with Store(root / "corpus") as store:
        write_json(root / "corpus-inputs.json", {kind: store.objects(kind)
            for kind in ("character", "behavior", "persona", "evidence", "source")})
    return value


def required_training_facts(cases, train_count):
    facts = {e for c in cases if c["knowledge_status"] == "known_fact_new_context" for e in c["evidence_ids"]}
    if len(facts) > train_count:
        raise ValueError("训练目标太少，不能覆盖冻结的已知事实评测；请增加训练数或减少评测数量")
    return facts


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


def review_with_protocol_retries(store, teacher, record):
    failures = [f for f in store.objects("review_protocol_failure") if f["record_id"] == record.id
                and f.get("protocol_version") == REVIEW_PROTOCOL_VERSION]
    for _ in range(max(0, 3 - len(failures))):
        try:
            return review_dialogue(store, teacher, record)
        except AdapterError as exc:
            if exc.code != "review_protocol":
                raise
    raise AdapterError("review_protocol_exhausted", "当前版本审核协议三次未通过；保留候选与错误回执，未接纳为训练样本。")


@contextmanager
def audited_design(root, binding, *, wanted, pilot, run_key):
    """Old approved corpora retain their original planning and review contracts."""
    if "curriculum_version" not in binding:
        yield None
        return
    blueprint = json.loads((root / "dataset-blueprint.json").read_text())
    if digest(blueprint) != binding["blueprint_sha256"]:
        raise ValueError("题目蓝图与冻结指纹不一致，请修订任务。")
    try:
        yield blueprint
    finally:
        write_question_audit(root, pilot=pilot, wanted=wanted, run_key=run_key)


def generate_dataset(root, spec, backend, *, pilot):
    binding = bootstrap(root, spec, backend)
    verify_corpus(root)
    eval_cases = [case for split in ("development", "heldout")
                  for case in read_rows(root / "evaluation" / f"{split}.jsonl")]
    required = required_training_facts(eval_cases, spec.train_count)
    if (root/"parent-context.json").is_file():
        parent = json.loads((root/"parent-context.json").read_text())
        eval_cases += parent["cases"] + [{"id":"ancestor-"+str(i), "group_id":"ancestor:"+str(i),
            "users":[q], "evidence_ids":[]} for i,q in enumerate(parent["openings"])]
    rng = random.Random(spec.seed)
    wanted = [("train", i) for i in range(spec.pilot_count if pilot else spec.train_count)]
    if not pilot:
        wanted += [("validation", i) for i in range(spec.validation_count)]
    records = []
    saved_spec = spec.model_dump()
    original = root / "spec.json"
    if original.is_file() and "kind" not in json.loads(original.read_text()):
        for field in ("kind", "source_entries", "suite_id", "suite_split", "learning_rate",
                      "effective_batch", "lora_rank", "lora_alpha"):
            saved_spec.pop(field, None)
    if original.is_file():
        historical = json.loads(original.read_text())
        for key in ("build_mode", "parent_dataset_id", "search_policy"):
            if key not in historical:
                saved_spec.pop(key, None)
    run_key = digest([saved_spec, binding])
    stopped = ""
    rejected_slots = []
    with audited_design(root, binding, wanted=wanted, pilot=pilot, run_key=run_key) as blueprint, Store(root / "corpus") as store:
        character = CharacterPack.model_validate(store.get("character", binding["character_id"]))
        pack = BehaviorPack.model_validate(store.get("behavior", binding["behavior_id"]))
        persona = PersonaSpec.model_validate(store.get("persona", binding["persona_id"]))
        legacy_teacher = Teacher(store, backend)
        legacy_teacher.strict_turn_review = True
        existing = {r["plan"]["id"]: r for r in store.objects("accepted")}
        all_plans = {p["id"]: p for p in store.objects("plan")}
        evidence = store.objects("evidence")
        if blueprint is not None:
            evidence = approved_evidence(evidence, blueprint)
        if any(e.get("source_type") == "reviewed_clip" for e in evidence):
            from .live_response import observed_context
            from .media_dataset import readback_receipts
            spoken = readback_receipts(evidence, store.objects("reviewed_media"))
            evidence = observed_context(evidence, store.objects("interaction"), readbacks=spoken)
        by_id = {e["id"]: e for e in evidence}
        def generate_slot(split, index):
            plan_id = f"unified:{split}:{index:05d}"
            # Stable per-slot randomness makes pilot and full-generation resumes identical.
            rng.seed(f"{spec.seed}:{split}:{index}")
            card = None
            if blueprint is not None:
                from .curriculum import design_slot

                card = {**design_slot(blueprint, split, index, required_facts=required), "split": split}
                if card["competency"] in {"voice_transfer", "situated_reaction"}:
                    from .live_response import live_anchors
                    anchors = live_anchors(e for e in evidence if e["split"] == split)
                    if anchors and not anchors.keys() & set(card["evidence_ids"]):
                        ids = sorted(anchors)
                        card["evidence_ids"] = [*card["evidence_ids"], ids[index % len(ids)]]
                selected = [by_id[eid] for eid in card["evidence_ids"]]
                category, turns = card["category"], card["turns"]
                teacher = CurriculumTeacher(store, backend, card, selected)
            else:
                teacher = legacy_teacher
                pool = [e for e in evidence if e["split"] == split and e["status"] == "eligible"]
                facts = [e for e in pool if "fact" in e["uses"]]
                if split == "train":
                    facts.sort(key=lambda e: (e["id"] not in required, e["id"]))
                voices = [e for e in pool if "expression" in e["uses"]]
                selected = list({e["id"]: e for e in [facts[index % len(facts)], voices[index % len(voices)]]}.values())
                category = ["alignment", "knowledge", "reaction", "reaction", "memory", "general"][index % 6]
                turns = 1 if index % 10 < 2 else rng.randint(2, 6) if index % 10 < 8 else rng.randint(7, 12)
            if plan_id in existing:
                record = DialogueRecord.model_validate(existing[plan_id])
                if card:
                    teacher.bind_screening(record.plan, all_plans, eval_cases)
                return record
            if plan_id in all_plans:
                plan = ScenarioPlan.model_validate(all_plans[plan_id])
            else:
                if card is not None:
                    draft = screen_question(store, teacher, plan_id=plan_id, run_key=run_key,
                        card=card, character=character, evidence=selected, all_plans=all_plans,
                        eval_cases=eval_cases, schema=ScenarioDraft)
                else:
                    category_instruction = {
                        "alignment": "普通日常交流，迁移表达方式；可以询问对方身份或分享小事，不要求完整项目策划。",
                        "knowledge": "直接用第二人称询问助手本人一项给定fact证据支持的经历、选择或感受；不是咨询方案，不让用户复述答案。",
                        "reaction": "用户分享眼前一件具体小事或真实困扰，给角色自然接话与反应的机会；不要求全套专业方案。",
                        "memory": "用户在实际多轮消息中提供临时信息、更正并追问；不得依赖未给出的共同历史。",
                        "general": "一个范围小且答案可验证的任务，如简单计算、短句翻译或限定格式改写；不要求长篇流程。",
                    }[category]
                    draft = backend.generate("制定一个有具体用户目的的全新对话情境，不写助手回复。"
                        "学生无system、无隐藏历史。opening不能点名目标角色或告诉助手它应扮演谁。"
                        "opening就是一条要真实发送的user消息，用用户口吻直接向对方说话，通常1至3句；"
                        "不能写‘场景说明’、‘情境说明’、第三人称访谈目标或生成任务，也不能预告后续对话步骤。"
                        "user_goal、user_background、emotional_cues、development、ending是教师专用计划，不得写进opening。"
                        "普通生活情境无需强行谈及角色履历；知识类自然询问资料，记忆类由用户在会话中给信息并更正。"
                        + category_instruction + "每轮只提出一个清楚、有限的交流目的。"
                        "只有uses包含fact的证据能支持本人经历；expression证据只迁移说话方式，不能当作新事实给用户或角色。"
                        "不同情境须实质不同。长聊至少三次实质信息变化与一次转题。\n"
                        + json.dumps({"character": character.name, "slot": plan_id, "category": category,
                            "turns": turns, "evidence": selected,
                            "previous_openings": [p["opening"] for p in all_plans.values()]}, ensure_ascii=False), ScenarioDraft)
                    if any(name in draft.opening for name in [character.name, *character.aliases] if name):
                        raise ValueError("计划开场泄漏目标角色身份，请重新生成新版本。")
                    if draft.opening.lstrip().startswith(("场景说明", "情境说明", "用户目标", "用户背景")):
                        raise ValueError("计划开场是教师场景说明，不能作为真实用户发言。")
                plan = ScenarioPlan(id=plan_id, split=split, category=category, family=f"{split}-scene-{index}",
                    **draft.model_dump(), turns=turns, context=AgentContext(), evidence_ids=[e["id"] for e in selected],
                    group_ids=sorted({g for e in selected for g in e["group_ids"]}), behavior_id=pack.id,
                    behavior_sha256=pack.fingerprint, song_ids=[], seed=spec.seed, input_policy="no_identity_v1",
                    student_system_mode="empty", character_id=character.id,
                    primary_fact_id=card.get("primary_fact_id") if card else None, run_fingerprint=run_key)
                store.put("plan", plan.id, plan)
                all_plans[plan.id] = plan.model_dump(mode="json")
            if card:
                teacher.bind_screening(plan, all_plans, eval_cases)
            accepted = None
            for attempt in range(3):
                key = {"plan": plan.model_dump(mode="json"), "attempt": attempt, "teacher": teacher.identity}
                candidate = None
                try:
                    raw = store.stage("unified_generation", key,
                        lambda: generate_dialogue(store, teacher, plan, persona, attempt))
                    record = DialogueRecord.model_validate(raw)
                    if card and card["competency"] == "grounded_knowledge" and not any(
                        card["primary_fact_id"] in claim.evidence_ids
                        for i in record.supervised_assistant_indices for claim in record.annotations[i].public_claims
                    ):
                        raise ValueError("知识题在受监督回复中没有标注要学习的主事实。")
                    reviewed = store.stage("unified_review", {"record": raw, "teacher": teacher.identity},
                        lambda: review_with_protocol_retries(store, teacher, record))
                    candidate = DialogueRecord.model_validate(reviewed)
                    passed = bool(candidate.reviews) and all(r.accepted for r in candidate.reviews)
                    outcome = {"status": "accepted" if passed else "rejected", "record_id": candidate.id,
                        "reasons": [reason for review in candidate.reviews for reason in review.reasons]
                            if candidate.reviews else ["missing_independent_review"]}
                except ValueError as exc:
                    if "Immutable object changed" in str(exc):
                        raise
                    outcome = {"status": "rejected", "reasons": ["invalid_candidate_or_review:" + str(exc)]}
                # Reuse the mature pipeline's feedback contract on the next attempt.
                attempt_id = digest([plan.run_fingerprint, plan.id, attempt])
                store.put("attempt_outcome", attempt_id, {"id": attempt_id, "recipe_id": "unified",
                    "plan_id": plan.id, "run_fingerprint": plan.run_fingerprint, "attempt": attempt, **outcome})
                if outcome["status"] == "accepted":
                    store.put("accepted", plan.id, candidate)
                    accepted = candidate
                    break
            if accepted is None:
                raise QuestionAttemptsExhausted(f"样本 {plan_id} 三次尝试均未通过审核；失败记录已保留。")
            return accepted

        ordering = wanted
        if spec.build_mode == "auto" and not pilot:
            ordering = sorted(wanted, key=lambda slot: (slot[1], slot[0] == "train"))
        for split, index in ordering:
            try:
                accepted = generate_slot(split, index)
            except (QuestionAttemptsExhausted, AdapterError) as exc:
                if spec.build_mode != "auto":
                    raise
                slot_failures = {"review_protocol_exhausted", "api_refusal", "api_invalid_output",
                                 "api_incomplete", "output_budget"}
                if isinstance(exc, AdapterError) and exc.code not in slot_failures:
                    if exc.code != "budget_exhausted" and not exc.retryable:
                        raise
                    stopped = str(exc)
                    break
                rejected_slots.append({"split":split,"index":index,"reason":str(exc)})
                continue
            records.append(accepted)
            write_rows(root / ("pilot.jsonl" if pilot else "dialogues.jsonl"), records)
        if stopped:
            # A budget stop can precede slots already accepted in the pilot.
            by_plan = {r["plan"]["id"]:r for r in store.objects("accepted")}
            records = [DialogueRecord.model_validate(by_plan[key]) for split,i in wanted
                       if (key := f"unified:{split}:{i:05d}") in by_plan]
        # Automatic builds check each candidate against the full parent and frozen suites at merge time.
        automatic = spec.build_mode == "auto"
        isolation = {"pending_merge": True} if automatic else assert_isolation(records, store)
    exported = [row for record in records for row in factory_rows(record)]
    from lf_tools.data import overlap_report
    if not automatic:
        overlap_report([{**r, "id": r["sample_id"]} for r in exported])
    output = root / ("pilot.jsonl" if pilot else "dialogues.jsonl")
    write_rows(output, records)
    if not pilot:
        # Reject overlap with frozen evaluation openings before any GPU work.
        eval_rows = [{"id": str(i)+":"+c["id"], "split": "test", "group_id": c["group_id"],
                      "messages": [{"role":"user", "content":u} for u in c["users"]]} for i,c in enumerate(eval_cases)]
        if not automatic:
            overlap_report([{**r,"id":r["sample_id"]} for r in exported] + eval_rows)
        write_rows(root / "records.jsonl", exported)
    return {"accepted": len(records), "stopped":stopped, "rejected_slots":rejected_slots, "split_counts": {s: sum(r.plan.split == s for r in records) for s in ("train", "validation")},
            "isolation": isolation, "supervised_replies": sum(len(r.supervised_assistant_indices) for r in records),
            "api_usage": backend.usage(), "quality": "independently_reviewed" if automatic else "automatic_review_passed; human stage acceptance is separate"}
