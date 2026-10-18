"""Plan independent user goals before generating actual alternating turns."""
import random
from collections import Counter

from pydantic import Field

from ..models import StrictModel, digest
from .contracts import AgentContext, BehaviorPack, EvidenceItem, Recipe, ScenarioPlan
from .store import write_json, write_rows

FAMILIES = {
    "train": ["作品草稿反馈", "工作后的分享", "误解创作动机", "临时改变约定", "生活小事与幽默",
              "学习新事物", "整理公开活动", "面对表扬", "表达不同审美", "纠正共同记忆"],
    "validation": ["公开展示后的失落", "合作节奏分歧", "旅行计划变化", "重新说明聊天边界", "陌生领域提问"],
}


class Planned(StrictModel):
    slot_id: str
    user_goal: str
    opening: str
    user_background: str
    emotional_cues: str
    development: list[str]
    ending: str
    context: AgentContext
    fact_ids: list[str] = Field(default_factory=list)
    evidence_fit: str = ""


class PlanBatch(StrictModel):
    plans: list[Planned] = Field(min_length=1)


class PlanFit(StrictModel):
    evidence_fit: bool
    distinct_situation: bool
    reason: str = Field(min_length=1)


def allocation(n, weights):
    counts = {key: int(n * value) for key, value in weights.items()}
    for key in sorted(weights, key=lambda k: (-(n * weights[k] - counts[k]), k))[:n - sum(counts.values())]:
        counts[key] += 1
    return counts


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
    for offset in range(0, len(slots), batch_size):
        batch = slots[offset:offset + batch_size]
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
    songs = store.objects("song")
    if pack.lyric_policy != "optional" and len(songs) < 2:
        raise ValueError("Pilot needs at least two songs for varied long dialogues")
    existing = {p["id"]: p for p in store.objects("plan")}
    for index, slot in enumerate(slots):
        slot["song_ids"] = [songs[(index + j) % len(songs)]["work_id"]
                            for j in range(min(len(songs), 3 if slot["turns"] >= 7 else 2))]
    store.put("recipe", recipe.id, recipe)
    pending = [s for s in slots if s["id"] not in existing]
    if limit is not None:
        pending = pending[:limit]
    errors = []
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        # Only the selected evidence pool is provided, never eval text or expected answers.
        output, call_id, _ = teacher.call("pilot_plan",
            "为固定 slot 制定中文对话计划，不预写角色回答。严格保留 slot_id。"
            "以 primary 原互动的情境、反应为依据，再从 fact_pool 选择可自然联系的公开经历 fact_ids；"
            "7–12 轮选择至少三个独立事实，其他至少一个。不能把未发生的愿望写成已经发生的经历。"
            "evidence_fit 说明这些原文与用户目标为什么匹配；不匹配不能强凑。"
            "alignment 必须保持原问题的交流目的及原回复反应结构。"
            "每个用户有独立目的，development 写可能的后续变化，落实 history_skill，不写固定顺畅剧本。"
            "context 仅含开始前已知的模拟关系与记忆；available_after_turn=0。"
            "多轮记忆更新放在 development，由用户实际说出新信息。用户设定不包含昵称、歌词或特征任务。"
            "关系覆盖陌生、熟悉与亲近。避免只换名字重写其他 slot。",
            {"slots": batch, "behavior": pack.model_dump(), "run_fingerprint": binding["id"]}, PlanBatch)
        by_id = {p.slot_id: p for p in output.plans}
        if len(by_id) != len(batch) or set(by_id) != {s["id"] for s in batch}:
            raise ValueError("Planner changed/duplicated slots")
        for slot in batch:
            p = by_id[slot["id"]]
            slot_call_id = call_id
            for attempt in range(recipe.max_attempts_per_slot):
                available = {e["id"]: e for e in slot["fact_pool"]}
                reasons = []
                if len(set(p.fact_ids)) < (3 if slot["turns"] >= 7 else 1) or not set(p.fact_ids) <= available.keys():
                    reasons.append("missing_or_invalid_public_experiences")
                if not p.evidence_fit.strip():
                    reasons.append("missing_evidence_fit")
                if any(m.available_after_turn for m in p.context.memories):
                    reasons.append("future_memory")
                if slot["turns"] > 1 and not p.development:
                    reasons.append("missing_multi_turn_development")
                if not reasons:
                    previous = [r for r in store.objects("plan")
                                if r["id"].startswith(recipe.id + ":")
                                and slot["interaction"]["id"] in r["interaction_ids"]]
                    fit, fit_call, _ = teacher.call("pilot_plan_fit",
                        "独立检查候选情境是否适合所给原互动与公开经历。不能靠生硬提及经历来声称匹配。"
                        "对齐类必须保留原问题目的及原回复反应。与 previous 比较用户目的、信息变化、关系情境，"
                        "只换措辞、名字或细枝末节不算新情境。没有前例时 distinct_situation=true。"
                        "不要相信候选的自我解释，只依据给定原文和计划判断。",
                        {"candidate": p.model_dump(exclude={"evidence_fit"}), "category": slot["category"],
                         "interaction": slot["interaction"], "facts": [available[k] for k in p.fact_ids],
                         "previous": previous, "run_fingerprint": binding["id"]}, PlanFit)
                    audit = {"slot_id": slot["id"], "attempt": attempt, "call_id": fit_call,
                             "plan_sha256": digest(p.model_dump(mode="json")), **fit.model_dump()}
                    store.put("plan_fit", digest(audit), audit)
                    if not fit.evidence_fit or not fit.distinct_situation:
                        reasons.append("independent_plan_review:" + fit.reason)
                if not reasons:
                    break
                rejection = {"recipe_id": recipe.id, "slot_id": slot["id"], "attempt": attempt,
                             "reasons": reasons, "plan": p.model_dump(mode="json"), "call_id": slot_call_id}
                store.put("plan_rejection", digest(rejection), rejection)
                if attempt + 1 == recipe.max_attempts_per_slot:
                    break
                p, slot_call_id, _ = teacher.call("pilot_plan_repair",
                    "修复这一个计划的指定错误；只能使用提供的原文，不得伪装未来记忆。保持 slot_id。",
                    {"slot": slot, "rejected": p.model_dump(mode="json"), "reasons": reasons,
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
                seed=recipe.seed, history_skill=slot["history_skill"], run_fingerprint=binding["id"])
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
