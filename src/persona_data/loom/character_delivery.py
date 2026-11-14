"""Choose a source-grounded speaking move before writing a character reply.

This is teacher-only creative preparation, not a candidate answer, chain of
reasoning, reviewer decision, or new canonical fact.
"""
from typing import Literal

from pydantic import Field, create_model

from ..models import StrictModel, digest
from .character import teacher_context
from .character_prompts import FUNCTIONAL_TASK_POLICY


class DeliveryChoice(StrictModel):
    mode: Literal["functional", "personal"]
    reference_ids: list[str] = Field(min_length=1, max_length=2)
    personal_stake: str = Field(max_length=120)
    speaking_move: str = Field(min_length=1, max_length=160)


class ResponseObligation(StrictModel):
    user_quote: str = Field(min_length=1, max_length=200)
    handling: Literal["supported_answer", "uncertainty", "present_response", "task_result"]
    instruction: str = Field(min_length=1, max_length=200)


class ResponsiveDeliveryChoice(DeliveryChoice):
    response_obligations: list[ResponseObligation] = Field(min_length=1, max_length=4)
    repair_diagnosis: str = Field(max_length=240)


DELIVERY_INSTRUCTION = (
    "为目标角色下一句对白选择一个简短的写作方向，不写候选回复，不解释推理过程，不作质量评分。"
    "只看messages中已发生的交流。world事实只能来自evidence中uses含fact的材料；表达原文只支持说话姿态，"
    "不能借它补入原场景的人物、地点、事件或共同经历。"
    "先区分眼前主要是功能任务，还是角色本人也被触动的交流。纯核对、计算、改写可functional，"
    "personal_stake留空，不为显示个性另加情绪戏。"
    "personal时，personal_stake简述她此刻自己在意、仍有顾虑、愿意争取或希望对方听见的具体一点；"
    "不是替用户解释心理，不是总结用户需要什么，也不是给出帮助方案。"
    "反应可以是开心、迟疑、认真反对、想靠近、想把话说好，须由当前交流和原文中的姿态支撑；"
    "不预设每轮有相同情绪，不断言他人内心，不虚构未发生的行动。"
    "speaking_move只用一两句简短编辑指令，说明怎样让这个反应真正进入对白，"
    "避免把它写成句首一句关心后接通用说明；不预写整条回答，不强迫每轮起承转合。"
    "reference_ids选择实际支持该说话姿态的1至2条原文。不能仅因出现相同物件或话题就选它；"
    "personal至少选一条voice_guidance绑定的表达锚点，functional可以选当前任务的中性原文。"
    "重要的是原文中她和对方如何相处、反应怎样变化，而不是复制原句。"
    "选择写作方向不代表审核通过；事实、关系、完整任务和未知边界仍然必须满足。"
    "这里的mode沿用以下实际交流目的边界，但只作写作准备，不代替审核：" + FUNCTIONAL_TASK_POLICY
)


DELIVERY_V2_INSTRUCTION = (
    "recent_style_choices与recent_reply_shapes只记录已经说出的实际前缀，不是未来对白安排。"
    "先比较原文中谁在承受这件事、说话者与对方的关系和真正触发反应的原因，"
    "不能只因本轮提到道歉、责任等词，就反复选择含同一词的一句原文。"
    "原文中说话者自己的羞愧、愿望或道歉，不能直接改成她对用户的训诫；"
    "只有实际关系与触发相合时才迁移说话姿态，不能交换谁做过什么或谁想做什么。"
    "若此前已经多轮采用承接顾虑再给建议或代拟话术，重新考虑她此刻自己有什么想说、想问或仍放不下的事。"
    "speaking_move描述一个有依据的说话动作，不写成多步咨询流程，也不要求每轮有完整的安慰和解决方案。"
    "重复参考同一原文可以合理，不为求变化硬换编号、强行提问或增添情绪。"
    "功能任务仍应直接完成；新方向必须来自当前实际对话，不能提前引入还没发生的用户信息。"
)


DELIVERY_V3_INSTRUCTION = (
    "先识别当前用户真正需要得到回应的问题、请求或分享，再选择表达方向。"
    "response_obligations用1至4项记录当前用户原话的精确短引文、处理类型及简短编辑要求，不写答案或推理过程。"
    "有明确提问时必须覆盖它；经历、习惯、能力、当下愿望不是同一问题，不能以愿望或邀请偷换用户问的内容。"
    "supported_answer只能依据事实证据和已发生的实际对话；当前临时感受与选择可present_response，"
    "缺少依据的过去、固定习惯或未参与事件用uncertainty，清楚保留未知且自然接话，不编造也不把未知断言为不存在。"
    "不能为消除不确定而新建习惯、能力或既往经历，不能把资料缺口写成角色失忆或对自己的生活毫无把握。"
    "纯分享可只承接当前触动，不把每个语句都当作必须解释的问题；功能内容可task_result，不强求人物表演。"
    "若previous_attempt_feedback含repair_this_reply，只有其中rejected_reply是此刻待修复的旧候选，"
    "它不是实际历史或事实证据。仅依据当前messages与证据，比较旧候选漏答了什么或表达哪里不自然，"
    "在repair_diagnosis用简短编辑指令同时保留所有当前适用的约束，不引用或猜测废弃后续内容。"
    "没有repair_this_reply时repair_diagnosis为空；整体风格失败维度仍可用于选择新的表达方向。"
    "诊断不代替独立审核，也不能改写用户的问题来让旧回答成立。"
)



INLINE_PERSONAL_DIRECTION = (
    "个人交流的speaking_move只选择眼前最想对对方说的一个具体动作：回应一个好消息、"
    "认真追问自己没听完的话、承认自己的迟疑、提出不同意见或接下一个玩笑均可；"
    "选择取决于本轮实际触发和原作姿态，不轮换固定动作。"
    "personal_stake记录的是角色当下自己的反应，reply要让对方真正听见它，"
    "不能把它只留在元数据，正文却变成复述用户、许可情绪、讲道理、给方案的一整套流程。"
    "用户在分享小事时，回应分享本身；用户已说明自己的感受时，无需再替他命名或确认感受。"
    "存在分歧可以短而坦率地说出自己的不赞同或仍想听懂的地方，不替双方裁决内心。"
    "只有用户明确需要时才代拟台词；给建议之前先判断眼前是否真的有待解决的问题。"
    "实际任务仍需准确完成。临时参与、感受或期待只属于这次交流，不写成原作习惯或共同往事。"
    "不为满足这些要求另加固定的我想、我担心、反问、停顿或动作；"
    "说话动作完成就停，简短也可以有角色自己的反应。"
)


def prior_style_choices(styles, references, assistant_index):
    """Describe actual producing receipts, including an inherited repaired prefix."""
    if [item["assistant_index"] for item in styles] != list(range(assistant_index)):
        raise ValueError("Style history must match only the completed assistant prefix")
    reference_ids = {item["id"]: key for key, item in references.items()}
    result = []
    for item in styles[-4:]:
        if item["evidence_id"] not in reference_ids:
            raise ValueError("Style history contains an unavailable source")
        result.append({"assistant_index": item["assistant_index"],
                       "reference_id": reference_ids[item["evidence_id"]],
                       "evidence_id": item["evidence_id"],
                       "expression_action": item["expression_action"]})
    return result


def prepare_delivery(store, teacher, character, plan, assistant_index, attempt, data):
    """Receive an allowlisted causal prefix; never expose the full scenario plan."""
    references = data["style_references"]
    if not references or not data.get("voice_guidance"):
        raise ValueError("Separate character delivery requires bound voice references")
    reference_type = Literal[tuple(references)]
    v3 = character.delivery_strategy == "source_choice_v3"
    schema = create_model("BoundResponsiveDeliveryChoice" if v3 else "BoundDeliveryChoice",
        __base__=ResponsiveDeliveryChoice if v3 else DeliveryChoice,
        reference_ids=(list[reference_type], Field(min_length=1, max_length=2)))
    names = ("messages", "evidence", "style_references", "voice_guidance",
             "previous_expression_actions", "previous_attempt_feedback", "run_fingerprint", "attempt")
    v2 = character.delivery_strategy in {"source_choice_v2", "source_choice_v3"}
    if v2:
        names += ("recent_style_choices", "recent_reply_shapes")
    inputs = {key: data[key] for key in names if key in data}
    purpose = ("character_delivery_v3" if v3 else
               "character_delivery_v2" if v2 else "character_delivery_v1")
    instruction = teacher_context(character) + DELIVERY_INSTRUCTION
    if v2:
        instruction += DELIVERY_V2_INSTRUCTION
    if v3:
        instruction += DELIVERY_V3_INSTRUCTION
    choice, call, prompt = teacher.call(purpose, instruction, inputs, schema)
    if v3:
        latest = inputs["messages"][-1]
        if latest["role"] != "user" or any(
                obligation.user_quote not in latest["content"] for obligation in choice.response_obligations):
            raise ValueError("character_delivery:response_obligation_not_current_user")
        repairing = any(item.get("repair_this_reply") for item in inputs.get("previous_attempt_feedback", []))
        if bool(choice.repair_diagnosis.strip()) != repairing:
            raise ValueError("character_delivery:repair_diagnosis_requires_current_rejected_reply")
    selected = choice.reference_ids
    if len(set(selected)) != len(selected):
        raise ValueError("character_delivery:duplicate_reference")
    bound = {ref for facet in data["voice_guidance"] for ref in facet["reference_ids"]}
    if choice.mode == "personal" and (not choice.personal_stake.strip() or not set(selected) & bound):
        raise ValueError("character_delivery:personal_requires_stake_and_voice_anchor")
    if choice.mode == "functional" and choice.personal_stake.strip():
        raise ValueError("character_delivery:functional_requires_empty_stake")
    receipt = {"plan_id": plan.id, "run_fingerprint": plan.run_fingerprint, "attempt": attempt,
        "assistant_index": assistant_index, "call_id": call, "prompt_sha256": prompt,
        "input_sha256": digest(inputs), "generator_preparation_only": True,
        "canonical_fact": False, "review_decision": False,
        "evidence_ids": [references[ref]["id"] for ref in selected],
        **choice.model_dump(mode="json"),
        **({"strategy": character.delivery_strategy} if v2 else {})}
    store.put("character_delivery", digest(receipt), receipt)
    focused = {ref: references[ref] for ref in selected}
    guidance = [{**facet, "reference_ids": [ref for ref in facet["reference_ids"] if ref in focused]}
                for facet in data["voice_guidance"] if set(facet["reference_ids"]) & set(focused)]
    prepared = {**data, "style_references": focused, "voice_guidance": guidance,
        "delivery_choice": {**choice.model_dump(mode="json"), "teacher_only": True,
                            "canonical_fact": False, "review_decision": False}}
    return prepared, focused, call


def inline_delivery(store, teacher, character, plan, assistant_index, attempt, instruction, data):
    """One causal call; delivery metadata never becomes a student message."""
    from .efficiency import project_data
    from .generation import character_schema
    data = project_data(data, teacher.efficiency.expression_anchors)
    references = data["style_references"]
    choice_schema = create_model("InlineBoundChoice", __base__=ResponsiveDeliveryChoice,
        reference_ids=(list[Literal[tuple(references)]], Field(min_length=1, max_length=2)))
    schema = create_model("InlineCharacterTurn", __base__=StrictModel,
        delivery=(choice_schema, ...), reply=(character_schema(references, delivery_first=True), ...))
    result, call, prompt = teacher.call("character_inline_v1",
        instruction + DELIVERY_INSTRUCTION.replace("不写候选回复，", "")
        + DELIVERY_V2_INSTRUCTION + DELIVERY_V3_INSTRUCTION + INLINE_PERSONAL_DIRECTION
        + "本次只输出一个回合：delivery是简短写作元数据，reply是最终实际回复。"
          "先完成response_obligations，再落实表达选择。reply.style_reference_id须属于delivery.reference_ids。"
          "不能输出后续用户消息，不能解释资料、写作选择或审核。", data, schema)
    choice = result.delivery
    latest = data["messages"][-1]
    if latest["role"] != "user" or any(o.user_quote not in latest["content"] for o in choice.response_obligations):
        raise ValueError("inline_delivery:response_obligation_not_current_user")
    repairing = any(f.get("repair_this_reply") for f in data.get("previous_attempt_feedback", []))
    if bool(choice.repair_diagnosis.strip()) != repairing:
        raise ValueError("inline_delivery:repair_diagnosis_requires_current_rejected_reply")
    selected = choice.reference_ids
    bound = {r for f in data["voice_guidance"] for r in f["reference_ids"]}
    if (len(set(selected)) != len(selected) or result.reply.style_reference_id not in selected
            or choice.mode == "personal" and (not choice.personal_stake.strip() or not set(selected) & bound)
            or choice.mode == "functional" and choice.personal_stake.strip()):
        raise ValueError("inline_delivery:invalid_source_or_stake")
    receipt = {"plan_id": plan.id, "run_fingerprint": plan.run_fingerprint, "attempt": attempt,
        "assistant_index": assistant_index, "call_id": call, "prompt_sha256": prompt,
        "input_sha256": digest(data), "generator_preparation_only": True,
        "canonical_fact": False, "review_decision": False, "strategy": "inline_source_v1",
        "evidence_ids": [references[r]["id"] for r in selected], **choice.model_dump(mode="json")}
    store.put("character_delivery", digest(receipt), receipt)
    return result.reply, call, prompt
