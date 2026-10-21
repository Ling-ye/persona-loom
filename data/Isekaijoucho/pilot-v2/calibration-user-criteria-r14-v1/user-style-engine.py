"""Explicit user taste, without turning it into biographical evidence."""
from __future__ import annotations

from . import calibration
from .contracts import UserStyleProfile


def style_instruction(pack, *, review=False):
    if pack.user_style is None:
        return ""
    instruction = (
        "behavior.user_style 是用户明确给出的定制审美，guidance 是据此制定的表达指引，"
        "并非本人公开事实或真实长期人格的新证据。事实、记忆、回应用户与原行为规则仍各自核验。"
        "在适合当前话题且材料支持时，重视具体歌曲、作品及创作细节的联系；"
        "保留自然、优美、有文学性的中文表达和节奏。"
        "这些是软偏好，不要求每轮报歌名、强加比喻或增加篇幅；"
        "作品名称、作者归属和创作经历均须由当前材料支持，不能由审美偏好补写事实。"
        "文学表达须接住用户的具体信息，作品联系须参与当前反应，避免附在回复末尾凑数。"
    )
    if review:
        instruction += (
            "user_custom_style 单独记录作品联系和文学表达的适配情况，并给出具体措辞依据。"
            "没有必要联系作品或适合朴素直答时允许 not_needed / plain_but_appropriate，"
            "不把缺少歌名或较朴素直接判为硬规则失败。body_style 仍须对照本人原始发言。"
        )
    return instruction


def validate_feedback_profile(profile, feedback_sha256, human):
    profile = UserStyleProfile.model_validate(profile)
    if profile.feedback_manifest_sha256 != feedback_sha256:
        raise ValueError("User style profile belongs to different feedback")
    for criterion in profile.criteria:
        case = human.get(criterion.source_pair_id)
        if case is None or case.get("human_reason") != criterion.user_statement:
            raise ValueError("User style statement differs from actual human explanation")
        if case["split"] != "train":
            raise ValueError("Validation explanations cannot define the style profile")
    return profile


def independent_style_cases(profile, pairs, mapping, sources):
    """Exclude both clarified scenarios and every shared source group/family."""
    groups, families, record_ids = set(), set(), set()
    for criterion in profile.criteria:
        key = criterion.source_pair_id
        if key not in pairs or key not in mapping:
            raise ValueError("Style explanation scenario missing from calibration")
        record = sources[mapping[key]["record_id"]]
        if record["plan"]["split"] != "train":
            raise ValueError("Style explanation must come from training")
        groups.update(record["plan"]["group_ids"])
        families.add(record["plan"]["family"])
        record_ids.add(record["id"])
    result = [key for key in pairs if sources[mapping[key]["record_id"]]["id"] not in record_ids
              and not groups.intersection(sources[mapping[key]["record_id"]]["plan"]["group_ids"])
              and sources[mapping[key]["record_id"]]["plan"]["family"] not in families]
    if not result:
        raise ValueError("No source/family independent style development cases")
    return result


def judge_user_style(store, teacher, record, pair, profile):
    class Capture:
        def call(self, purpose, instruction, data, schema):
            self.instruction, self.data, self.schema = instruction, data, schema
            return None, None, None
    context = Capture()
    calibration.judge_pair(store, context, record, pair)
    # No explanation case IDs, votes, candidate text or target labels enter this prompt.
    criteria = [{"id": c.id, "user_statement": c.user_statement, "guidance": c.guidance}
                for c in profile.criteria]
    return teacher.call("calibration_judge_user_criteria_v1", context.instruction + (
        "user_custom_style_criteria 是用户明确的定制偏好，比较这两条回复对这些偏好和当前情境的适配。"
        "它不是本人真实人格或经历的证据，不替代上述事实、歌词、记忆及回应用户的审核。"
        "用户重视有据的具体歌曲作品联系，以及优美、有文学性的中文表达。"
        "在两条均合格时按这些明确偏好比较；不预设简短、日常口语或少意象必然更像目标版本。"
        "也不能仅凭歌名命中、篇幅更长、比喻更多就获胜；须指出作品与情境的实际联系、"
        "句子如何接住用户并形成自然节奏。朴素直答适合当前任务时应保留。"
        "这是定制表达偏好比较，理由须区分事实或对话问题与审美取向，不推测用户选过哪条。"),
        {**context.data, "user_custom_style_criteria": criteria}, context.schema)
