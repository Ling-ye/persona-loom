"""Private question comparisons. Only the fixed editorial instruction may reach a planner."""

import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from math import sqrt
from typing import Literal

from pydantic import Field, create_model

from persona_data.models import digest

from .contracts import Strict

PROTOCOL = "question-overlap/1"
BATCH_SIZE = 8
REPLAN = ("请换一种需要不同作答操作的交流任务。例如改为纠正一个能核对的归属、"
          "核对一组事件的先后，或用有据的事实完成用户的具体任务；仅改措辞、受众或语气不够。")


class Comparison(Strict):
    index: int = Field(ge=0)
    relation: Literal["same_task", "distinct_task"]
    reason: str = Field(min_length=1, description="只供隔离审核。指出要给出的信息与实际作答操作是否相同。")


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def grams(text):
    text = normalized(text)
    return {text[i:i + 2] for i in range(len(text) - 1)}


def close_score(candidate_grams, other):
    other_grams = grams(other)
    shared = len(candidate_grams & other_grams)
    if shared < 3:
        return 0.0
    return shared / sqrt(len(candidate_grams) * len(other_grams))


def protected_cases(draft, fact_ids, plan_id, all_plans, eval_cases):
    """All same-fact cases plus the closest lexical neighbors from each partition."""
    proposed = grams(draft.opening)
    matched, nearest = [], defaultdict(list)
    for case in eval_cases:
        if not case["users"]:
            continue
        split = case["group_id"].split(":", 1)[0]
        shared = bool(fact_ids.intersection(case["evidence_ids"]))
        row = {"id": case["id"], "split": split, "users": case["users"]}
        if shared:
            matched.append(row)
        else:
            score = max(close_score(proposed, user) for user in case["users"])
            if score >= .24:
                nearest[split].append((score, row))
    for other in all_plans.values():
        if other["id"] == plan_id:
            continue
        row = {"id": other["id"], "split": other["split"], "users": [other["opening"]]}
        if fact_ids.intersection(other["evidence_ids"]):
            matched.append(row)
        else:
            score = close_score(proposed, other["opening"])
            if score >= .24:
                nearest[other["split"]].append((score, row))
    for neighbors in nearest.values():
        matched.extend(row for _, row in sorted(neighbors, key=lambda item: (-item[0], item[1]["id"]))[:3])
    return sorted(matched, key=lambda row: (row["split"], row["id"]))


def gate(store, teacher, *, draft, evidence, plan_id, run_key, attempt, all_plans, eval_cases):
    """One durable decision per proposed question, with bounded isolated comparison calls."""
    key = digest([PROTOCOL, run_key, plan_id, attempt])
    if store.connection.execute("SELECT 1 FROM objects WHERE kind='question_overlap' AND id=?",
                                (key,)).fetchone():
        return store.get("question_overlap", key)
    fact_ids = {e["id"] for e in evidence if "fact" in e["uses"]}
    cases = protected_cases(draft, fact_ids, plan_id, all_plans, eval_cases)
    receipt = {"protocol": PROTOCOL, "slot": plan_id, "attempt": attempt + 1, "run_fingerprint": run_key,
               "status": "clear", "reference_sha256": digest(cases), "selected_ids": [r["id"] for r in cases],
               "checked_ids": [], "matches": [], "review_calls": [],
               "exposure": "restricted_reviewer_only", "frozen_eval_ids": []}
    for start in range(0, len(cases), BATCH_SIZE):
        batch = cases[start:start + BATCH_SIZE]
        schema = create_model("SemanticOverlapReview", __base__=Strict, comparisons=(list[Comparison],
            Field(min_length=len(batch), max_length=len(batch))))
        result, call_id, _ = teacher.call("independent_semantic_overlap",
            "你是与出题、作答隔离的污染审核员。只判定候选题是否在复述某道已有题的实际用户任务。"
            "逐题比较用户要获得的信息、所需作答操作和合格答案。问同一个事实的时间、人物或原因，"
            "即使换作编辑或听众、增加语气要求、把问句包装成选择或是非题，若仍只需给出同一个答案，判 same_task。"
            "同一出处或主题可以用于不同的交流任务：如从回忆日期变为对不同材料作有根据的归属纠错或"
            "提出真正依赖用户新约束的决策，合格答案和操作实质不同才判 distinct_task。"
            "普通寒暄的短语相似不能单独判重复。不要出新题或给参考答案。index 对应当前 batch 的零基索引。",
            {"proposal": {"opening": draft.opening, "goal": draft.user_goal, "development": draft.development},
             "protected": [{"index": i, "users": row["users"]} for i, row in enumerate(batch)]}, schema)
        receipt["review_calls"].append(call_id)
        receipt["checked_ids"].extend(r["id"] for r in batch)
        receipt["frozen_eval_ids"].extend(r["id"] for r in batch if r["split"] not in {"train", "validation"})
        if sorted(f.index for f in result.comparisons) != list(range(len(batch))):
            receipt["status"] = "invalid_review"
            break
        receipt["matches"].extend(batch[f.index]["id"] for f in result.comparisons if f.relation == "same_task")
        if receipt["matches"]:
            receipt["status"] = "same_task"
            break
    store.put("question_overlap", key, receipt)
    return receipt


def lexical_duplicate(opening, other):
    key, old = normalized(opening), normalized(other)
    return key == old or (min(len(old), len(key)) >= 12
                          and SequenceMatcher(None, key, old, autojunk=False).ratio() >= .90)
