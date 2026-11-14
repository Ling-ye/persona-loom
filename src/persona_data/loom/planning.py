"""Plan independent user goals before generating actual alternating turns."""
import random
import re
from collections import Counter

from pydantic import Field

from ..models import StrictModel, digest
from .character import character_for, teacher_context, voice_dossier
from .character_prompts import instruction as character_instruction
from .contextual_policy import contextual_prompt
from .contracts import AgentContext, BehaviorPack, EvidenceItem, Recipe, ScenarioPlan
from .input_policy import PLAN_INSTRUCTION, plan_errors, slot_metadata
from .pilot import minimum_fact_count
from .store import write_json, write_rows

FAMILIES = {
    "train": ["作品草稿反馈", "工作后的分享", "误解创作动机", "临时改变约定", "生活小事与幽默",
              "学习新事物", "整理公开活动", "面对表扬", "表达不同审美", "纠正共同记忆"],
    "validation": ["公开展示后的失落", "合作节奏分歧", "旅行计划变化", "重新说明聊天边界", "陌生领域提问"],
}


class Planned(StrictModel):
    slot_id: str
    user_goal: str = Field(description="普通用户自己的交流目的；不是角色回复的写作任务。")
    opening: str = Field(description="可以原样作为 messages 中首条 user 消息的中文原话；不是如何回答的说明。")
    user_background: str = Field(description="仅用户自身背景和开始前已知信息；不含角色的昵称、歌词、事实或特征任务。")
    emotional_cues: str = Field(description="用户的情绪线索。")
    development: list[str] = Field(description="用户可能补充、纠正、反驳、转题或更新的信息；只写用户行动，不指挥角色如何回应。")
    ending: str
    context: AgentContext
    fact_ids: list[str] = Field(default_factory=list)
    evidence_fit: str = ""


class PlanBatch(StrictModel):
    plans: list[Planned] = Field(min_length=1)


class PlanFit(StrictModel):
    evidence_fit: bool
    distinct_situation: bool
    user_role_integrity: bool
    category_fit: bool
    history_skill_fit: bool
    reason: str = Field(min_length=1)


class FitRow(PlanFit):
    slot_id: str


class FitBatch(StrictModel):
    fits: list[FitRow]


PILOT_USER_CONTRACT = (
    "opening 必须是一条可原样发出的真实用户消息，例如‘我只是想分享今天画完的小画，先别提修改建议。’，"
    "不能写‘先承接用户、再感谢’等角色作答说明。"
    "user_goal、user_background、emotional_cues、development、ending 会提供给独立用户模拟器；"
    "这些字段只能描述用户自己的目的、状态、可能发言及收尾，不得含角色应说什么、该引用什么经历或如何插入歌词。"
    "角色的昵称、歌词和特征要求由角色生成器单独接收，不能泄漏进用户设定。"
    "落实 slot.category：memory 需要实际使用 context 中的既有关系/记忆；general 包含可验证的通用任务。"
    "development 的变化须能检验 history_skill，但不能预定角色回答。"
    "计划保持简洁：opening 为一至三句用户原话；development 为二至五个可能变化，每个一两句话，"
    "单轮可以为空。不要罗列角色作答步骤来填充计划。"
)


PILOT_PLAN_CONTRACT = (
    "alignment 的首次交流必须保留原问题目的及原回复反应结构，不能用换话题来回避重复。"
    "多轮可以在此基础上发展，但后续用户目的、实际新增信息或关系变化须与 previous 中的完整对话路径有实质区别；"
    "同一句玩笑换个说法、换称呼或仅增加介绍给朋友的用途，不构成独立情境。"
    "修订时同时解决所有失败项，不能修好差异性却丢掉对齐目的。"
    "其他类别可把有依据的反应方式迁移到新情境，仍须遵守原文的适用限制。"
    "knowledge 要实际询问、核验或运用选中的公开知识；不能只在普通分享中附带引用经历。"
    "多轮的关键补充、纠正或记忆更新应在 development 中作为后来可能出现的信息，"
    "不能全部提前放进 opening，也不能以空白、重述开场或角色应答步骤代替。"
    "只规划用户可能怎样发展，不预写角色回复。协调同批次的情境，并对照 previous 避免重复。"
)


def all_previous_interaction_plans(store, recipe, slot):
    """The planner and repairer need the same relevant history as the reviewer."""
    previous = [p for p in store.objects("plan") if p["id"].startswith(recipe.id + ":")]
    if not getattr(recipe, "production", None):
        return [p for p in previous if slot["interaction"]["id"] in p["interaction_ids"]]
    # Validation openings and developments never enter the training planner.
    previous = [p for p in previous if p["split"] == slot["split"]]
    recent = {p["id"] for p in previous[-8:]}
    related = [p for p in previous if p["id"] in recent or p["family"] == slot["family"]
               or slot["interaction"]["id"] in p["interaction_ids"]
               or (slot.get("primary_fact_id") and p.get("primary_fact_id") == slot["primary_fact_id"])]
    # These are user intentions, never prior answers or judge/editorial prose.
    return [{k: p[k] for k in ("id", "family", "category", "user_goal", "opening", "development", "ending")}
            for p in related]



def previous_interaction_plans(store, recipe, slot):
    rows = all_previous_interaction_plans(store, recipe, slot)
    if not (recipe.optimization and recipe.optimization.efficiency):
        return rows
    from .efficiency import relevance
    query = slot["family"] + slot["history_skill"]
    same = [r for r in rows if r.get("split", slot["split"]) == slot["split"]]
    return sorted(same, key=lambda r: -relevance(query, str(r)))[:4]


def pilot_plan_input(slot):
    """Short selection IDs prevent copy errors; canonical evidence stays in the store."""
    return {**slot,
            **({"production_instruction": "scene_mode=daily 是轻松日常互动，task 是世界内有具体目标的任务，"
                "knowledge 是有据角色知识。required_primary 非空时以该事实为主要知识目标。"
                "interlocutor=stranger 时，opening 必须自然说明自己是陌生人而非博士；不能称呼此人为博士，"
                "开场还须自然说明与博士有关且会在当前交流中持续相关的任务、传话或分歧；"
                "让提及博士本来就有交流目的，不靠回复端硬加假设类比。博士不必在场；"
                "用户不能指导角色如何称呼自己，也不能假定彼此熟悉。默认对象仍为博士。"}
               if slot.get("scene_mode") else {}),
            "fact_pool": [{**e, "id": f"F{i:02d}"}
                                  for i, e in enumerate(slot["fact_pool"], 1)],
            "fact_selection": {"minimum": slot.get("minimum_facts", minimum_fact_count(slot["turns"])),
                               **({"required_primary": "F01"} if slot.get("primary_fact_id") else {}),
                               "instruction": "fact_ids 仅填写本槽位 fact_pool 的 F01、F02 等短编号。"}}


def calendar_errors(context):
    """Check explicit descriptions of the current day, not past/future weekend plans."""
    if context.current_time is None or not context.scene:
        return []
    match = re.match(r"^(?:(?:当前|现在|当天)(?:是|为)?)?(周末|工作日|(?:周|星期)[一二三四五六日天])"
                     r"(?=的|早|上|下|中|傍|晚|午|夜|私聊|聊天|[，,。\s]|$)", context.scene.strip())
    if not match:
        return []
    label, day = match[1], context.current_time.weekday()
    if label == "周末":
        valid = day >= 5
    elif label == "工作日":
        valid = day < 5
    else:
        valid = day == {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}[label[-1]]
    return [] if valid else [f"scene_calendar_conflict:{context.current_time.isoformat()} is weekday={day}; scene={label}"]


def allocation(n, weights):
    counts = {key: int(n * value) for key, value in weights.items()}
    for key in sorted(weights, key=lambda k: (-(n * weights[k] - counts[k]), k))[:n - sum(counts.values())]:
        counts[key] += 1
    return counts


def split_batches(slots, batch_size):
    """Partition selected work before any teacher call, including interleaved pilots."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    partitions = {}
    for slot in slots:
        split = slot["split"]
        evidence = [*slot.get("evidence", []), *slot.get("fact_pool", [])]
        if slot.get("primary"):
            evidence.append(slot["primary"])
        if any(item["split"] != split for item in evidence):
            raise ValueError("Planner source split differs from slot: " + slot["id"])
        partitions.setdefault(split, []).append(slot)
    for partition in partitions.values():
        for offset in range(0, len(partition), batch_size):
            yield partition[offset:offset + batch_size]


def plan(store, teacher, recipe: Recipe, batch_size=6, limit=None, persona_id="isekaijoucho-evidence-v1"):
    if recipe.pilot:
        return plan_pilot(store, teacher, recipe, batch_size, limit, persona_id)
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    evidence = [EvidenceItem.model_validate(e) for e in store.objects("evidence") if e["status"] == "eligible"]
    interactions = {i["evidence_id"]: i for i in store.objects("interaction") if i["question"]}
    songs = store.objects("song")
    if not songs and pack.lyric_policy != "optional":
        raise ValueError("BehaviorPack requires a song library")
    rng, slots, gaps = random.Random(recipe.seed), [], []
    for split, target in recipe.targets.items():
        facts = [e for e in evidence if e.split == split and "fact" in e.uses]
        style = [e for e in evidence if e.split == split and "expression" in e.uses]
        aligned = [e for e in style if e.id in interactions]
        categories = [k for k, n in allocation(target, recipe.planned_count_weights or recipe.token_mixture).items()
                      for _ in range(n)]
        turns = [1] * allocation(target, recipe.turn_mixture).get("1", 0)
        for key, n in allocation(target, recipe.turn_mixture).items():
            if "-" in key:
                low, high = map(int, key.split("-"))
                turns += [rng.randint(low, high) for _ in range(n)]
        rng.shuffle(categories)
        rng.shuffle(turns)
        for index, (category, length) in enumerate(zip(categories, turns, strict=True)):
            slot_id = f"{recipe.id}:{split}:{index:04d}"
            expressions = aligned if category == "alignment" else style
            if not facts or not expressions:
                gaps.append({"slot_id": slot_id, "reason": "insufficient_split_specific_evidence", "category": category})
                continue
            chosen = [facts[index % len(facts)], expressions[index % len(expressions)]]
            family = FAMILIES[split][index % len(FAMILIES[split])]
            slots.append({"id": slot_id, "split": split, "category": category, "family": family,
                          "turns": length, "evidence": [e.model_dump(mode="json", exclude={"human_verification"})
                                                       if e.human_verification is None else e.model_dump(mode="json")
                                                       for e in chosen],
                          "interactions": [interactions[e.id] for e in chosen if e.id in interactions],
                          "song_ids": [songs[index % len(songs)]["work_id"]] if songs else []})
    store.put("recipe", recipe.id, recipe)
    planned = []
    existing = {p["id"]: p for p in store.objects("plan")}
    if limit is not None:
        slots = slots[:limit]
    for batch in split_batches(slots, batch_size):
        if all(s["id"] in existing for s in batch):
            planned.extend(ScenarioPlan.model_validate(existing[s["id"]]) for s in batch)
            continue
        output, call_id, _ = teacher.call("plan", (
            "为每个固定 slot 制定一个中文多轮对话情境，只返回计划，不写角色回复。严格保留 slot_id。"
            "用户必须有自己的交流目标，允许反驳、只想分享、误解后补充、话题改变。development 是用户可采取的变化，"
            "不是预写对话。不同 slot 内容须不同，不能仅替换名字。情境必须能自然联系所给公开经历。"
            "alignment 使用原问题及原回复的情境结构；其他类别按指定 category。"
            "context 中的共同记忆明确是模拟输入，不要写入本人档案。当前时间不得早于引用的公开事件。"
            "不要把未来对话内容放入初始记忆。记忆冲突允许同时提供不确定记录；更新使用 supersedes。"
            "关系覆盖陌生、熟悉、亲近。用户设定不得包含歌词、昵称和角色特征任务。"),
            {"slots": batch, "behavior_constraints": pack.model_dump(mode="json")}, PlanBatch)
        by_id = {p.slot_id: p for p in output.plans}
        batch_call_id = call_id
        if len(by_id) != len(batch) or set(by_id) != {s["id"] for s in batch}:
            raise ValueError("Planner changed or duplicated reserved slot IDs")
        for slot in batch:
            call_id = batch_call_id
            if slot["id"] in existing:
                planned.append(ScenarioPlan.model_validate(existing[slot["id"]]))
                continue
            p = by_id[slot["id"]]
            for attempt in range(recipe.max_attempts_per_slot):
                if not any(m.available_after_turn for m in p.context.memories):
                    break
                rejection = {"slot": slot["id"], "attempt": attempt, "plan": p.model_dump(mode="json"),
                             "reason": "initial_context_contains_future_memory"}
                store.put("plan_rejection", digest(rejection), rejection)
                repaired, call_id, _ = teacher.call("plan_repair",
                    "修复这一个情境计划。只保留开始对话前已知的记忆，available_after_turn 必须为 0。"
                    "把未来变化写入 development，禁止通过改时间字段把未来信息伪装成已知。保持 slot_id。",
                    {"slot": slot, "rejected_plan": p.model_dump(mode="json"), "attempt": attempt}, Planned)
                if repaired.slot_id != slot["id"]:
                    raise ValueError("Repair changed the reserved slot ID")
                p = repaired
            if any(m.available_after_turn for m in p.context.memories):
                gaps.append({"slot_id": slot["id"], "reason": "future_memory_retries_exhausted"})
                continue
            item = ScenarioPlan(
                id=slot["id"], split=slot["split"], category=slot["category"], family=slot["family"],
                turns=slot["turns"], **p.model_dump(exclude={"slot_id", "fact_ids", "evidence_fit"}),
                evidence_ids=[e["id"] for e in slot["evidence"]],
                interaction_ids=[i["id"] for i in slot["interactions"]],
                group_ids=sorted({g for e in slot["evidence"] for g in e["group_ids"]} | {"family:" + slot["family"]}),
                behavior_id=pack.id, behavior_sha256=pack.fingerprint, song_ids=slot["song_ids"], seed=recipe.seed,
            )
            store.put("plan", item.id, item)
            store.put("plan_provenance", item.id, {"call_id": call_id, "recipe_sha256": digest(recipe.model_dump())})
            planned.append(item)
        write_rows(store.root / (recipe.id + "-plans.jsonl"), planned)
    write_rows(store.root / (recipe.id + "-plans.jsonl"), planned)
    report = {"planned": len(planned), "targets": recipe.targets, "gaps": gaps,
              "complete": len(planned) == sum(recipe.targets.values()),
              "categories": dict(Counter(p.category for p in planned)),
              "mixture_note": "计划按数量初始分配；发布统计真实受监督正文 token，不能把条数当作 token 配方达标。"}
    write_json(store.root / (recipe.id + "-plan-report.json"), report)
    return report


def plan_pilot(store, teacher, recipe, batch_size, limit, persona_id):
    from .contracts import PersonaSpec
    from .pilot import evidence_slots, preflight, run_binding
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and limit must be positive")
    report = preflight(store, recipe)
    if not report["ready"]:
        raise ValueError("Natural source material is not ready; see pilot-preflight gaps before generating")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    binding = run_binding(store, recipe, persona, teacher)
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    slots, _, _ = evidence_slots(store, recipe)
    character = character_for(store, pack, recipe=recipe)
    songs = store.objects("song")
    if pack.lyric_policy != "optional" and len(songs) < 2:
        raise ValueError("Pilot needs at least two songs for varied long dialogues")
    existing = {p["id"]: p for p in store.objects("plan")}
    for index, slot in enumerate(slots):
        slot["song_ids"] = [songs[(index + j) % len(songs)]["work_id"]
                            for j in range(min(len(songs), max(2, minimum_fact_count(slot["turns"]))))]
    store.put("recipe", recipe.id, recipe)
    pending = [s for s in slots if s["id"] not in existing]
    if limit is not None:
        pending = pending[:limit]
    def local_reasons(slot, p, available):
        reasons = []
        minimum = slot.get("minimum_facts", minimum_fact_count(slot["turns"]))
        if len(set(p.fact_ids)) < minimum:
            reasons.append(f"public_experiences_count: need>={minimum}; got={len(set(p.fact_ids))}")
        invalid = sorted(set(p.fact_ids) - available.keys())
        if invalid:
            reasons.append("invalid_fact_selection:" + ",".join(invalid)
                           + "; allowed=" + ",".join(available))
        if not p.evidence_fit.strip():
            reasons.append("missing_evidence_fit")
        if any(m.available_after_turn for m in p.context.memories):
            reasons.append("future_memory")
        reasons.extend(calendar_errors(p.context))
        reasons.extend(plan_errors(slot, p))
        if recipe.production:
            from .character_production import production_plan_errors
            reasons.extend(production_plan_errors(store, recipe, slot, p))
        if slot["turns"] > 1 and not any(change.strip() for change in p.development):
            reasons.append("missing_multi_turn_development")
        user_setup = "\n".join([p.opening, p.user_goal, p.user_background, p.emotional_cues,
                                 *p.development, p.ending])
        if any(token in user_setup for token in ("BehaviorPack", "fact_ids", "song_ids", "public_claims")):
            reasons.append("character_generation_metadata_in_user_setup")
        return reasons

    fit_instruction = contextual_prompt(pack, "plan_fit", (teacher_context(character) + "独立检查候选计划的 evidence_fit、distinct_situation、"
                         "user_role_integrity、category_fit、history_skill_fit，依据所给事实与表达原文，"
                         "不把角色背景塞进用户发言；记忆在本次对话中提供，alignment 迁移反应而非复述原文。"
                         "knowledge须让指定主要事实成为知识交流依据。其他类别的事实只是可用背景，"
                         "未把这些事实写成用户话题不单独构成evidence_fit失败；实际引用时仍须有据且不越界。"
                         "alignment/reaction检查表达和反应迁移依据，memory检查本次会话中的信息更新，"
                         "general检查可验证的世界内任务；不要为事实落点强迫它们变成剧情知识问答。"
                         "检查 boundary_focus 与 identity_focus 是否能在指定轮次自然落实。"
                         "若有 scene_mode/interlocutor/primary_fact_id，检查日常/任务/知识构成、陌生人开场和主要事实目标符合指定值。"
                         "标签为空时不要求对应专项测试。单轮可以整合当前用户提供的更正、承诺或分歧，"
                         "不要求不存在的后续回合；多轮才检查后续信息变化。"
                         "7至12轮需有至少三个可自然展开的实质变化，不接受把同一玩笑或同一计算反复确认来凑轮数。"
                         if character else
                        "独立检查候选情境是否适合所给原互动与公开经历。不能靠生硬提及经历来声称匹配。"
                        "对齐类必须保留原问题目的及原回复反应。与 previous 比较用户目的、信息变化、关系情境，"
                        "只有 alignment 要求保留原场景交流目的；其他类别可以迁移到不同话题和新情境，"
                        "检查所借鉴的具体反应结构是否有依据及适用限制，而不是要求复演原视频事件。"
                        "例如日常询问和玩笑中的互动方式可用于新的分享，但不能据此推断长期私人偏好。"
                        "只换措辞、名字或细枝末节不算新情境。没有前例时 distinct_situation=true。"
                        "不要相信候选的自我解释，只依据给定原文和计划判断。"
                        "user_role_integrity 检查 opening 是否真实用户原话，以及用户字段是否混入角色回答指令。"
                        "如‘先感谢、再回应’、‘每回合自称/唱词/引用经历’出现在用户设定中则失败；"
                        "用户可以自然请求任务，但不能扮演角色导演。category_fit 检查计划是否实际训练指定类别，"
                        "memory 要使用既有关系/记忆，general 要有可验证通用任务。history_skill_fit 检查用户后续变化"
                        "能否检验指定能力，不接受仅贴标签。按给定 turns 判断实际可用轮次："
                        "单轮只检查当前发言对已知场景或记忆的整合，不要求不存在的后续发言或 development；"
                        "多轮则必须有实际可用的后续变化，不能把所有补充都放在 opening。" + PILOT_USER_CONTRACT
                        + (PLAN_INSTRUCTION + "identity_focus 对应的用户行为缺失时 user_role_integrity=false。"
                           if recipe.input_policy else "")))

    def fit_inputs(slot, p, available):
        previous = previous_interaction_plans(store, recipe, slot)
        return {"candidate": p.model_dump(mode="json", exclude={"evidence_fit"}), "category": slot["category"],
                         **({"student_input": slot_metadata(slot)} if recipe.input_policy else {}),
                         "history_skill": slot["history_skill"], "turns": slot["turns"],
                         "interaction": slot["interaction"], "facts": [{**available[k], "id": k} for k in p.fact_ids],
                         **({"fact_use": "required_primary_knowledge" if slot.get("primary_fact_id")
                             else "optional_background_not_required_topic"} if character else {}),
                         **({"fact_selection": {k: available[k]["id"] for k in p.fact_ids},
                             "primary_fact_selection": "F01"} if slot.get("primary_fact_id") else {}),
                         "previous": previous, "run_fingerprint": binding["id"]}

    errors = []
    # Limit first: regrouping must not change which formal slots make up this milestone.
    for batch in split_batches(pending, batch_size):
        # One split per teacher context; even a pilot may interleave train/validation slots.
        output, call_id, _ = teacher.call("pilot_plan",
            contextual_prompt(pack, "plan", (character_instruction(character, "plan") if character else (
            "为固定 slot 制定中文对话计划，不预写角色回答。严格保留 slot_id。"
            "以 primary 原互动的情境、反应为依据，再从 fact_pool 选择可自然联系的公开经历 fact_ids；"
            "公开事实数量须达到每个 slot.fact_selection.minimum，选择不同经历或不同有据细节，"
            "使至少每两轮有一个新的公开经历角度；fact_ids 只填写 F01、F02 等本槽位的短编号。"
            "不能把未发生的愿望写成已经发生的经历。"
            "evidence_fit 说明这些原文与用户目标为什么匹配；不匹配不能强凑。"
            "alignment 必须保持原问题的交流目的及原回复反应结构。"
            "每个用户有独立目的，development 写可能的后续变化，落实 history_skill，不写固定顺畅剧本。"
            "context 仅含开始前已知的模拟关系与记忆；available_after_turn=0。"
            "模拟日期与场景中的星期、周末、工作日必须一致；不确定就不添加星期描述。"
            "多轮记忆更新放在 development，由用户实际说出新信息。用户设定不包含昵称、歌词或特征任务。"
            "关系覆盖陌生、熟悉与亲近。避免只换名字重写其他 slot。" + PILOT_PLAN_CONTRACT + PILOT_USER_CONTRACT
            + (PLAN_INSTRUCTION if recipe.input_policy else "")))),
            {"slots": [pilot_plan_input(s) for s in batch], "behavior": pack.model_dump(),
             **({"voice_profile": voice_dossier(store, character)} if character and character.voice_facets else {}),
             "previous": {s["id"]: previous_interaction_plans(store, recipe, s) for s in batch},
             "run_fingerprint": binding["id"]}, PlanBatch)
        by_id = {p.slot_id: p for p in output.plans}
        if len(by_id) != len(batch) or set(by_id) != {s["id"] for s in batch}:
            raise ValueError("Planner changed/duplicated slots")
        prefits = {}
        if getattr(teacher, "efficiency", None):
            candidates = []
            for slot in batch:
                candidate = by_id[slot["id"]]
                available = {f"F{i:02d}": e for i, e in enumerate(slot["fact_pool"], 1)}
                if not local_reasons(slot, candidate, available):
                    candidates.append({"slot_id": slot["id"], **fit_inputs(slot, candidate, available)})
            if candidates:
                fits, batch_call, batch_prompt = teacher.call("pilot_plan_fit_batch",
                    fit_instruction + "逐项独立审核candidates，按slot_id返回全部结果；一项失败不影响其他项。",
                    {"candidates": candidates, "run_fingerprint": binding["id"]}, FitBatch)
                if {f.slot_id for f in fits.fits} != {c["slot_id"] for c in candidates} or len(fits.fits) != len(candidates):
                    raise ValueError("Batch fit changed or duplicated slots")
                prefits = {f.slot_id: (PlanFit.model_validate(f.model_dump(exclude={"slot_id"})),
                                      batch_call, batch_prompt) for f in fits.fits}
        for slot in batch:
            p = by_id[slot["id"]]
            slot_call_id = call_id
            for attempt in range(recipe.max_attempts_per_slot):
                available = {f"F{i:02d}": e for i, e in enumerate(slot["fact_pool"], 1)}
                reasons = local_reasons(slot, p, available)
                if not reasons:
                    fit, fit_call, _ = (prefits[slot["id"]] if attempt == 0 and slot["id"] in prefits else
                        teacher.call("pilot_plan_fit", fit_instruction, fit_inputs(slot, p, available), PlanFit))
                    audit = {"slot_id": slot["id"], "attempt": attempt, "call_id": fit_call,
                             "plan_sha256": digest(p.model_dump(mode="json")),
                             "fact_selection": {k: available[k]["id"] for k in p.fact_ids}, **fit.model_dump()}
                    store.put("plan_fit", digest(audit), audit)
                    failed = [name for name in ("evidence_fit", "distinct_situation", "user_role_integrity",
                                               "category_fit", "history_skill_fit") if not getattr(fit, name)]
                    if failed:
                        reasons.append("independent_plan_review:" + ",".join(failed) + ":" + fit.reason)
                if not reasons:
                    break
                rejection = {"recipe_id": recipe.id, "slot_id": slot["id"], "attempt": attempt,
                             "reasons": reasons, "plan": p.model_dump(mode="json"), "call_id": slot_call_id}
                store.put("plan_rejection", digest(rejection), rejection)
                if attempt + 1 == recipe.max_attempts_per_slot:
                    break
                p, slot_call_id, _ = teacher.call("pilot_plan_repair",
                    contextual_prompt(pack, "plan_repair", (character_instruction(character, "plan") + "修复 rejected 中的 reasons。" if character else (
                    "修复这一个计划的指定错误；只能使用提供的原文，不得伪装未来记忆。保持 slot_id。"
                    "所有原约束仍然有效：公开事实数量必须达到 slot.fact_selection.minimum；"
                    "fact_ids 必须用本槽位 fact_pool 的 F01、F02 等短编号，不能复制哈希或引用其他槽位。"
                    + PILOT_PLAN_CONTRACT + PILOT_USER_CONTRACT
                    + (PLAN_INSTRUCTION if recipe.input_policy else "")))),
                    {"slot": pilot_plan_input(slot), "rejected": p.model_dump(mode="json"), "reasons": reasons,
                     **({"voice_profile": voice_dossier(store, character)} if character and character.voice_facets else {}),
                     "previous": previous_interaction_plans(store, recipe, slot),
                     "attempt": attempt + 1, "run_fingerprint": binding["id"]}, Planned)
                if p.slot_id != slot["id"]:
                    raise ValueError("Repair changed slot identity")
            if reasons:
                errors.append({"slot_id": slot["id"], "reasons": reasons})
                continue
            chosen = [slot["primary"], *[available[k] for k in dict.fromkeys(p.fact_ids)]]
            item = ScenarioPlan(id=slot["id"], split=slot["split"], category=slot["category"],
                family=slot["family"], turns=slot["turns"],
                **p.model_dump(exclude={"slot_id", "fact_ids", "evidence_fit"}),
                evidence_ids=list(dict.fromkeys(e["id"] for e in chosen)),
                interaction_ids=[slot["interaction"]["id"]],
                group_ids=sorted({g for e in chosen for g in e["group_ids"]} | {"family:" + slot["family"]}),
                behavior_id=pack.id, behavior_sha256=pack.fingerprint, song_ids=slot["song_ids"],
                seed=recipe.seed, history_skill=slot["history_skill"], run_fingerprint=binding["id"],
                **slot_metadata(slot))
            store.put("plan", item.id, item)
            store.put("plan_provenance", item.id, {"call_id": slot_call_id, "run_fingerprint": binding["id"],
                                                  "evidence_fit": p.evidence_fit, "natural": slot["natural"]})
    all_plans = [p for p in store.objects("plan") if p["id"].startswith(recipe.id + ":")]
    order = {s["id"]: i for i, s in enumerate(slots)}
    all_plans.sort(key=lambda p: order[p["id"]])
    write_rows(store.root / (recipe.id + "-plans.jsonl"), all_plans)
    report = {"planned": len(all_plans), "targets": recipe.targets, "gaps": errors,
              "complete": len(all_plans) == sum(recipe.targets.values()), "run_fingerprint": binding["id"]}
    write_json(store.root / (recipe.id + "-plan-report.json"), report)
    return report
