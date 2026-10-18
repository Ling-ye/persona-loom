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


class PlanBatch(StrictModel):
    plans: list[Planned] = Field(min_length=1)


def allocation(n, weights):
    counts = {key: int(n * value) for key, value in weights.items()}
    for key in sorted(weights, key=lambda k: (-(n * weights[k] - counts[k]), k))[:n - sum(counts.values())]:
        counts[key] += 1
    return counts


def plan(store, teacher, recipe: Recipe, batch_size=6, limit=None):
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
                turns=slot["turns"], **p.model_dump(exclude={"slot_id"}),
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
