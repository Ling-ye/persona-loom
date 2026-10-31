"""Small, losslessly pooled blind-review batches with per-pair receipts."""
from copy import deepcopy
from collections import defaultdict

from pydantic import Field

from ..models import StrictModel, digest
from .character_data_review import BlindJudgment, audit_input
from .efficiency import project_data
from .prompt_packing import render_prompt

SINGLE_INSTRUCTION = (
    "根据原文证据独立比较两条回复，来源未知。仅从masked_style比较人物风格，完整A/B和history核查事实、"
    "行为、记忆与关系。未知不编造，不凭博士称呼或姓名判人物感。分别判定A/B是否合格；纯功能任务"
    "中性允许但不是人物风格胜利。给出胜负和具体理由。不要推断哪个是原样本，不参考先前裁判。"
)
BATCH_INSTRUCTION = SINGLE_INSTRUCTION + (
    "本次有最多4组彼此独立的对话。必须分别给出每个pair_id的完整判断，不得借用另一组的历史或事实。"
    "common为完全相同的字段，合并进每组context。voice_profile.anchor_refs将该组原始锚点键映射到"
    "expression_pool中的完整证据；directions里的引用仍指原始键。只使用该组明确引用的锚点和evidence，"
    "池里其他材料不属于该组。此表示仅去除逐字重复材料，不能省略任何一组的事实、关系或表达核查。"
    "review_binding只用于审计；不要据此猜测候选来源。输出每个pair_id一次，reason指出具体措辞与承接。"
)
PURPOSE = "character_delegated_blind_batch_v1"


class PairDecision(BlindJudgment):
    pair_id: str = Field(min_length=1)


class BatchDecision(StrictModel):
    pairs: list[PairDecision]


def blind_context(store, character, original, pair):
    context = audit_input(store, character, original)
    context.pop("messages")
    context.pop("style_view")
    masked = {}
    for key in ("A", "B"):
        text = pair[key]
        for marker in (character.name, *character.aliases, character.default_interlocutor):
            text = text.replace(marker, "")
        masked[key] = text
    return {**context, "history": pair["history"], "A": pair["A"], "B": pair["B"], "masked_style": masked}


def pooled_inputs(contexts, binding):
    if not 1 <= len(contexts) <= 4 or len({ident for ident, _ in contexts}) != len(contexts):
        raise ValueError("Blind batches need one to four unique pairs")
    expanded = []
    pool = {}
    for ident, original in contexts:
        data = deepcopy(original)
        profile = data.get("voice_profile")
        if isinstance(profile, dict) and "anchors" in profile:
            anchors = profile.pop("anchors")
            refs = {}
            for key, value in anchors.items():
                sha = digest(value)
                pool[sha] = value
                refs[key] = sha
            profile["anchor_refs"] = refs
        expanded.append((ident, data))
    first = expanded[0][1]
    common = {key: value for key, value in first.items()
              if all(key in data and data[key] == value for _, data in expanded[1:])
              and key not in {"history", "A", "B", "masked_style"}}
    payload = {"review_binding": binding, "common": common, "expression_pool": pool,
               "pairs": [{"pair_id": ident, "context": {k: v for k, v in data.items() if k not in common}}
                         for ident, data in expanded]}
    for ident, original in contexts:
        if unpack_context(payload, ident) != original:
            raise ValueError("Blind context pooling changed evidence or candidate content")
    return payload


def unpack_context(payload, ident):
    rows = [r for r in payload["pairs"] if r["pair_id"] == ident]
    if len(rows) != 1:
        raise ValueError("Unknown/duplicate blind pair")
    data = {**deepcopy(payload["common"]), **deepcopy(rows[0]["context"])}
    profile = data.get("voice_profile")
    if isinstance(profile, dict) and "anchor_refs" in profile:
        profile["anchors"] = {key: deepcopy(payload["expression_pool"][sha])
                              for key, sha in profile.pop("anchor_refs").items()}
    return data


def validate_batch(result, ids):
    rows = result.pairs
    if len(rows) != len(ids) or {r.pair_id for r in rows} != set(ids):
        raise ValueError("Blind batch omitted, duplicated or substituted a pair")
    if any(not r.reason.strip() for r in rows):
        raise ValueError("Every blind decision requires a concrete reason")
    return {r.pair_id: BlindJudgment.model_validate(r.model_dump(exclude={"pair_id"})) for r in rows}


def recorded_single(store, teacher, pair, inputs, authorization_id):
    """Reuse only an exact, already bound historical single-pair decision."""
    existing = [r for r in store.objects("character_blind_review")
                if r.get("pair_sha256") == digest(pair) and r.get("input_sha256") == digest(inputs)
                and r.get("authorization_id") == authorization_id and not r.get("protocol")]
    if not existing:
        return None
    data = inputs
    policy = getattr(teacher, "efficiency", None)
    profile = getattr(teacher, "prompt_profile", "legacy_v1")
    binding = {"purpose": "character_delegated_blind_v1", "schema": BlindJudgment.model_json_schema(),
               **teacher.identity}
    if policy:
        data = project_data(data, policy.expression_anchors)
        binding["effort"] = policy.purpose_effort.get(binding["purpose"], "high")
    prompt = render_prompt(SINGLE_INSTRUCTION, data, profile)
    binding["prompt"] = prompt
    if profile != "legacy_v1":
        binding.update(prompt_profile=profile, task_data_sha256=digest(data))
    call_id = digest(binding)
    call = store.get("teacher_call", call_id)
    if any(call.get(k) != v for k, v in binding.items()):
        raise ValueError("Recorded blind judgment input/teacher changed")
    result = BlindJudgment.model_validate(call["result"])
    if any(r.get("call_id") != call_id or r.get("prompt_sha256") != digest(prompt)
           or any(r.get(k) != v for k, v in result.model_dump().items()) for r in existing):
        raise ValueError("Recorded blind receipt differs from its actual call")
    return result


def recorded_batch(store, teacher, inputs):
    data = project_data(inputs, teacher.efficiency.expression_anchors)
    prompt = render_prompt(BATCH_INSTRUCTION, data, teacher.prompt_profile)
    binding = {"purpose": PURPOSE, "prompt": prompt, "schema": BatchDecision.model_json_schema(),
               **teacher.identity, "prompt_profile": teacher.prompt_profile,
               "task_data_sha256": digest(data)}
    binding["effort"] = teacher.efficiency.purpose_effort.get(PURPOSE, "high")
    call_id = digest(binding)
    call = store.get("teacher_call", call_id)
    if any(call.get(k) != v for k, v in binding.items()) or call.get("prompt_sha256") != digest(prompt):
        raise ValueError("Blind batch input/identity differs from the recorded call")
    return BatchDecision.model_validate(call["result"]), call_id, digest(prompt)


def judge_blind_pairs(store, teacher, recipe, character, pairs, mapping, originals, authorization_id, *, verify_only=False):
    from .character_authorization import authorization_at
    authorization_at(store, recipe, authorization_id, "data_calibration")
    contexts = {p["id"]: blind_context(store, character, originals[mapping[p["id"]]["record_id"]], p)
                for p in pairs}
    results, pending = {}, defaultdict(list)
    by_id = {p["id"]: p for p in pairs}
    for pair in pairs:
        ident = pair["id"]
        prior = recorded_single(store, teacher, pair, contexts[ident], authorization_id)
        if prior is not None:
            results[ident] = prior
        else:
            split = originals[mapping[ident]["record_id"]]["plan"]["split"]
            pending[split].append(ident)
    review_binding = {"recipe_sha256": digest(recipe.model_dump()), "character_sha256": character.fingerprint,
                      "authorization_id": authorization_id}
    for split in sorted(pending):
        ids = pending[split]
        for start in range(0, len(ids), 4):
            batch = ids[start:start + 4]
            projected = [(ident, project_data(contexts[ident], teacher.efficiency.expression_anchors))
                         for ident in batch]
            inputs = pooled_inputs(projected, {**review_binding, "split": split})
            result, call, prompt = (recorded_batch(store, teacher, inputs) if verify_only else
                                    teacher.call(PURPOSE, BATCH_INSTRUCTION, inputs, BatchDecision))
            decisions = validate_batch(result, batch)
            for ident in batch:
                decision = decisions[ident]
                receipt = {"protocol": "character_blind_batch/1", "call_id": call,
                           "prompt_sha256": prompt, "input_sha256": digest(inputs),
                           "pair_input_sha256": digest(dict(projected)[ident]),
                           "pair_sha256": digest(by_id[ident]), "batch_pair_ids": batch,
                           "reviewer": "agent", "authorization_id": authorization_id,
                           "teacher": teacher.identity, "independent_model": False,
                           "independent_call_granularity": "batch", **decision.model_dump()}
                key = digest([call, ident])
                if verify_only:
                    if store.get("character_blind_review", key) != receipt:
                        raise ValueError("Per-pair blind receipt differs from its actual batch result")
                else:
                    store.put("character_blind_review", key, receipt)
                results[ident] = decision
    labels = []
    for pair in pairs:
        decision = results[pair["id"]]
        original_side = "A" if mapping[pair["id"]]["A"] == "original" else "B"
        labels.append({**pair, "winner": decision.winner, "reason": decision.reason,
                       "original_accepted": getattr(decision, original_side + "_qualified")})
    return labels
