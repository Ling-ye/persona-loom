"""In-context human preferences with per-target source/family exclusion."""
from __future__ import annotations

from ..models import digest
from . import calibration


def evaluation_order(pairs, mapping, sources, seed=42):
    """Freeze a broad first twelve using only source metadata, never human winners."""
    ordered = sorted(pairs, key=lambda key: digest([seed, key]))
    first = [key for key in ordered if sources[mapping[key]["record_id"]]["plan"]["split"] == "validation"]
    for category in ("alignment", "knowledge", "reaction", "memory", "general"):
        count = sum(sources[mapping[key]["record_id"]]["plan"]["category"] == category for key in first)
        first += [key for key in ordered if key not in first
                  and sources[mapping[key]["record_id"]]["plan"]["category"] == category][:max(0, 2 - count)]
    for low, high in ((1, 1), (2, 6), (7, 12)):
        if not any(low <= sources[mapping[key]["record_id"]]["plan"]["turns"] <= high for key in first):
            extra = next((key for key in ordered if key not in first
                          and low <= sources[mapping[key]["record_id"]]["plan"]["turns"] <= high), None)
            if extra:
                first.append(extra)
    first += [key for key in ordered if key not in first][:max(0, 12 - len(first))]
    first = first[:12]
    return first + [key for key in ordered if key not in first]


def preference_examples(target, pairs, mapping, human, sources, *, limit=4, seed=42):
    """Validation choices and the target's source/family never become examples."""
    if not 1 <= limit <= 4:
        raise ValueError("Preference example limit must be between 1 and 4")
    target_groups = set(target.plan.group_ids)
    eligible = []
    for key, case in human.items():
        source = sources[mapping[key]["record_id"]]
        plan = source["plan"]
        if (plan["split"] != "train" or source["id"] == target.id
                or target_groups.intersection(plan["group_ids"])
                or plan["family"] == target.plan.family):
            continue
        if case["human_winner"] not in {"A", "B"}:
            continue
        eligible.append(key)
    eligible.sort(key=lambda key: (
        sources[mapping[key]["record_id"]]["plan"]["category"] != target.plan.category,
        digest([seed, target.id, key])))
    examples, receipts = [], []
    for i, key in enumerate(eligible[:limit]):
        pair = pairs[key]
        # Balance displayed labels without changing the content the human chose.
        winner = "A" if i % 2 == 0 else "B"
        swapped = human[key]["human_winner"] != winner
        examples.append({"id": key, "history": pair["history"],
                         "A": pair["B" if swapped else "A"], "B": pair["A" if swapped else "B"],
                         "winner": winner})
        source = sources[mapping[key]["record_id"]]
        receipts.append({"pair_id": key, "record_id": source["id"], "split": source["plan"]["split"],
                         "group_ids": source["plan"]["group_ids"], "family": source["plan"]["family"],
                         "display_swapped": swapped, "displayed_winner": winner})
    if not examples:
        raise ValueError("No independent training preference examples")
    return examples, receipts


def judge_with_preferences(store, teacher, record, pair, examples):
    class Capture:
        def call(self, purpose, instruction, data, schema):
            self.instruction, self.data, self.schema = instruction, data, schema
            return None, None, None
    context = Capture()
    calibration.judge_pair(store, context, record, pair)
    return teacher.call("calibration_judge_human_preferences_v1", context.instruction + (
        "preference_examples 是用户对其它合成候选的实际选择，且已排除当前情境、同来源组及同家族。"
        "这些选择没有附带文字理由；只据其可观察的措辞与反应归纳比较偏好，不替用户杜撰理由或心理。"
        "示例中的用户经历、关系、记忆和公开事实只属于各自上下文，不是当前对话的事实资料。"
        "当前两条回复的事实、歌词、身份和记忆仍以当前 evidence/interactions/songs/context 为准，"
        "人的风格偏好不豁免事实或规则错误。"
        "在合格回复之间，参考这些实际选择以及真实风格原文，比较角色表达与当前情境的适配；"
        "不要默认简短、较长、通用温柔、堆意象或某个 A/B 位置就更好。"
        "示例的 A/B 位置已重新平衡；只返回当前顶层 A/B 的 winner 和你的比较理由。"),
        {**context.data, "preference_examples": examples}, context.schema)
