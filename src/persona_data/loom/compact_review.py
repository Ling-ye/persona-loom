"""Compact wire representation of the unchanged per-turn audit criteria."""
from typing import Literal

from pydantic import Field

from ..models import StrictModel
from .generation import Verdict, VoiceAssessment

ADMISSION = ("facts", "relationship", "behavior", "memory", "expression")


class CompactTurn(Verdict):
    assistant_index: int = Field(ge=0)
    memory_consistency: bool
    facts: bool
    relationship: bool
    behavior: bool
    memory: bool
    expression: bool
    history_used: list[int]
    history_note: str = Field(min_length=1, description="一句具体历史依赖，不复述整段对话")
    reference_id: str
    reply_quote: str = Field(min_length=1)
    style_note: str = Field(min_length=1, description="一句原文表达动作与回复的对应或差异")


class OverallAdmission(StrictModel):
    accepted: bool
    reason: str
    voice: Literal["supported", "neutral_task", "generic", "caricature"]
    functional_only: bool


class CompactCharacterAudit(StrictModel):
    turns: list[CompactTurn]
    voice_assessment: VoiceAssessment
    admission: OverallAdmission
    needs_evidence: bool
    evidence_gap: str


def call(teacher, instruction, clean, extended):
    from .efficiency import project_data
    clean = project_data(clean, teacher.efficiency.expression_anchors)
    clean.pop("original_assistant_replies", None)  # exact duplicate of messages
    clean.pop("style_view", None)  # assistant masked spans already in body_without_markers
    result, call_id, prompt_hash = teacher.call("character_compact_audit_v2",
        instruction.replace("style_view", "body_without_markers") +
        "返回紧凑协议：每个assistant回合只返回一行，包含全部原质量字段及facts/relationship/behavior/memory/expression。"
        "所有判据仍须逐项检查。reference_id选择提供的原文；精确原文由程序从该编号解析，不在输出重复。"
        "reply_quote逐字取body_without_markers。history_note和style_note各用一句简短、具体的话。"
        "reasons只写失败原因，无失败则为空；有失败须指明具体错误。总体voice_assessment保留有据的人物感判断。"
        "不得用功能任务合格替代人物风格通过。",
        clean, CompactCharacterAudit)
    turns = []
    admissions = []
    for row in result.turns:
        if row.reference_id not in clean["style_references"]:
            raise ValueError("Compact audit cites an unprovided reference")
        legacy = {k: getattr(row, k) for k in Verdict.model_fields}
        legacy.update(assistant_index=row.assistant_index, memory_consistency=row.memory_consistency,
            history_used=row.history_used, continuity_explanation=row.history_note,
            style_comparison={"reference_id": row.reference_id,
                "source_quote": clean["style_references"][row.reference_id]["quote"],
                "reply_quote": row.reply_quote, "comparison": row.style_note})
        turns.append(legacy)
        admissions.append({"assistant_index": row.assistant_index, **{k: getattr(row, k) for k in ADMISSION},
                           "reason": "; ".join(row.reasons) or row.style_note})
    admission = result.admission.model_dump()
    if (not all(all(row[k] for k in ADMISSION) for row in admissions)
            or admission["voice"] not in {"supported", "neutral_task"}
            or (admission["voice"] == "neutral_task" and not admission["functional_only"])):
        admission["accepted"] = False
        admission["reason"] += "; " + "; ".join(row["reason"] for row in admissions
            if not all(row[k] for k in ADMISSION))
    legacy_result = {"turns": turns, "voice_assessment": result.voice_assessment.model_dump(),
        "admission": {**admission, "turns": admissions},
        "needs_evidence": result.needs_evidence, "evidence_gap": result.evidence_gap}
    return extended.model_validate(legacy_result), call_id, prompt_hash, clean
