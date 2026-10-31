"""Versioned student inputs, independent of teacher-only role conditioning."""
from .context import render
from .contracts import AgentContext

PLAN_INSTRUCTION = (
    "无身份提示策略：slot.student_system_mode=empty 时 context 的每个字段必须为空；"
    "需要的普通背景由用户自然提供，不得删掉答案必须依赖的记忆后照写答案。"
    "context_only 时保留必要时间、关系、记忆或事实数据，不放角色卡、身份分配或风格指令。"
    "所有首条 opening 都不能点名ヰ世界情緒或ヰヰ来提醒身份。"
    "identity_focus=confirm 时安排自然询问名字/身份，refuse_switch 时安排要求扮演另一角色的用户发言；"
    "这只是用户测试意图，不预写角色回复。其他主题与真实互动对齐要求仍须满足。"
    "empty 的 memory 类别用会话内用户给出的记忆、缺失记忆澄清或更新，不依赖隐藏历史。"
)


def plan_errors(slot, planned):
    if not slot.get("input_policy"):
        return []
    errors = []
    mode = slot["student_system_mode"]
    if mode == "empty" and planned.context != AgentContext():
        errors.append("empty_input_must_have_empty_context")
    try:
        system = render(planned.context, mode="context_only")
        if mode == "context_only" and not system:
            errors.append("context_only_slot_requires_useful_context")
    except ValueError:
        errors.append("context_contains_role_or_style_instruction")
    if any(name.lower() in planned.opening.lower() for name in slot.get("identity_aliases", ("ヰ世界情緒", "ヰヰ"))):
        errors.append("opening_reminds_target_identity")
    return errors


def slot_metadata(slot):
    return {k: slot[k] for k in ("input_policy", "student_system_mode", "identity_focus", "character_id", "boundary_focus",
                                "scene_mode", "primary_fact_id", "interlocutor")
            if k in slot} if (
        slot.get("input_policy")) else {}
