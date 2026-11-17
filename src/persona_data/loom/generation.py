"""Alternating user/character generation and independent review."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Union, get_args

from pydantic import Field, create_model, model_serializer

from ..models import AdapterError, StrictModel, digest
from .character import (
    character_for,
    eligible_for_character,
    required_reply_errors,
    reviewable_plans,
    voice_dossier,
    voice_guidance,
)
from .character_delivery import prior_style_choices
from .character_prompts import RESPONSIVE_USER
from .character_prompts import instruction as character_instruction
from .context import assert_student_messages, student_prefix
from .contextual_policy import contextual_errors, contextual_length, contextual_prompt
from .contracts import (
    BehaviorPack,
    Claim,
    DialogueRecord,
    Message,
    PersonaSpec,
    Review,
    ScenarioPlan,
    Transform,
    TurnAnnotation,
)
from .store import file_hash, write_rows

REVIEW_PROTOCOL_VERSION = "structured-history-v3"


class UserReply(StrictModel):
    content: str = Field(min_length=1)


class SimulatedUserReply(UserReply):
    conversation_finished: bool = Field(description="这条用户消息是否明确结束本次交流；必须与正文一致。")


class CharacterReply(StrictModel):
    content: str = Field(min_length=1)
    public_claims: list[Claim]
    lyric_song_id: str | None
    lyric_text: str | None
    traits: list[str]
    distinctive_trait: str | None


class GroundedCharacterReply(CharacterReply):
    style_reference_id: str = Field(description="style_references 的短编号")
    expression_action: str = Field(min_length=1, description="本轮实际采用的简短表达动作，例如具体感叹后坦率改口；不是质量自评")


def delivery_first_schema(schema):
    """Put observable delivery choices before prose without changing record fields."""
    properties = schema["properties"]
    first = ("style_reference_id", "expression_action")
    schema["properties"] = {key: properties[key] for key in (*first, *properties)}


class DeliveryFirstCharacterReply(GroundedCharacterReply):
    model_config = {"json_schema_extra": delivery_first_schema}


def character_schema(references, *, delivery_first=False):
    if not references:
        return CharacterReply
    base = DeliveryFirstCharacterReply if delivery_first else GroundedCharacterReply
    return create_model("GroundedCharacterReply", __base__=base,
                        style_reference_id=(Literal[tuple(references)], Field(description="选择实际支持表达动作的原文编号")))


def actor_call(store, teacher, character, plan, turn, attempt, call_ids, instruction, data, schema):
    """Optional teacher-only preparation; legacy generation keeps its exact call."""
    if character and getattr(teacher, "efficiency", None):
        from .character_delivery import inline_delivery
        return inline_delivery(store, teacher, character, plan, turn, attempt, instruction, data)
    if character and character.delivery_strategy in {"source_choice_v1", "source_choice_v2", "source_choice_v3"}:
        from .character_delivery import prepare_delivery
        if not plan.run_fingerprint:
            raise ValueError("Separate delivery requires a versioned run")
        data, focused, preparation_call = prepare_delivery(
            store, teacher, character, plan, turn, attempt, data)
        call_ids.append(preparation_call)
        schema = character_schema(focused, delivery_first=True)
        instruction += (
            "delivery_choice是本轮已选择的简短写作方向，不是原作事实、用户记忆或审核结论。"
            "让其中的具体反应自然发生在说话中，不把personal_stake或speaking_move原样解释给用户，"
            "也不只在句首加一句情绪然后回到通用说明。"
            "明确任务仍需完整准确；functional时自然完成任务即可，不另加人物表演。")
        if character.delivery_strategy == "source_choice_v3":
            instruction += (
                "response_obligations是本轮需回应的实际用户内容，不是事实证据或已写好的答案。"
                "先完成其中明确的问题、请求或澄清，再自然表达自己的反应；不能用想参与的愿望代替对经历或习惯的回答。"
                "repair_diagnosis只针对当前旧候选的缺口，修复时同时保持事实、关系、自然度和完整回应，"
                "不复述诊断、不给资料或审核流程作解释，也不能为了回答得确定而虚构个人过去。")
    return teacher.call("character_turn", instruction, data, schema)


def recent_reply_shapes(messages, annotations):
    """Describe only already spoken replies; never prescribe a future dialogue script."""
    replies = [m.content for m in messages if m.role == "assistant"]
    result = []
    for text, note in list(zip(replies, annotations, strict=True))[-4:]:
        parts = [(text.find(c.text), "experience") for c in note.public_claims if c.text in text]
        if note.lyric_text and note.lyric_text in text:
            parts.append((text.index(note.lyric_text), "lyric"))
        result.append({"assistant_index": note.assistant_index, "opening": text[:40], "ending": text[-30:],
                       "components_in_order": [kind for _, kind in sorted(parts)],
                       "experience_texts": [c.text for c in note.public_claims]})
    return result


class Verdict(StrictModel):
    factual_support: bool
    reaction_fit: bool
    body_style: bool
    continuity: bool
    customization: bool
    chinese_naturalness: bool
    responsive: bool
    reasons: list[str]
    unsupported_claims: list[str]


class StyleComparison(StrictModel):
    reference_id: str = Field(description="style_references 中的短编号，如 S01")
    source_quote: str = Field(min_length=1, description="该 reference.quote 中实际存在的精确连续片段")
    reply_quote: str = Field(min_length=1, description="该轮 body_without_markers 中实际存在的连续片段")
    comparison: str = Field(min_length=1, description="对照原文的具体表达动作，说明相似处或差异；不靠昵称、歌词打分")


class TurnVerdict(Verdict):
    assistant_index: int = Field(ge=0)
    memory_consistency: bool
    history_used: list[int] = Field(description="完整 messages 的零基索引。第二轮起至少引用一条当前用户消息之前的实际回合。")
    continuity_explanation: str = Field(min_length=1)
    style_comparison: StyleComparison | None = None


class TurnVerdicts(StrictModel):
    turns: list[TurnVerdict]


def complete_review_schema(base, count, offset=0, *, strict_history=False):
    turns_type = base.model_fields["turns"].annotation
    if strict_history:
        turn_type = get_args(turns_type)[0]
        variants = []
        for i in range(count):
            current_user = offset + 2 * i
            shared = {"assistant_index": (Literal[i], Field(description="本条所审核的固定助手回合编号"))}
            if i == 0:
                variants.append(create_model("FirstTurnVerdict", __base__=turn_type, **shared,
                    history_used=(list[Literal[current_user]], Field(max_length=1))))
                continue
            variants.append(create_model(f"ContinuousTurn{i}", __base__=turn_type, **shared,
                continuity=(Literal[True], ...),
                history_used=(list[Literal[tuple(range(offset, current_user))]],
                    Field(min_length=1, description="支持连续性判断的此前回合索引；当前用户消息不能代替此前历史。"))))
            variants.append(create_model(f"DiscontinuousTurn{i}", __base__=turn_type, **shared,
                continuity=(Literal[False], ...),
                history_used=(list[Literal[tuple(range(offset, current_user + 1))]],
                    Field(description="无法确认历史连续性时可为空，不得编造依赖。"))))
        turns_type = list[Union[tuple(variants)]]
    return create_model("CompleteTurnVerdicts", __base__=base,
        turns=(turns_type, Field(min_length=count, max_length=count,
            description=f"完整审核全部{count}个assistant回合，按assistant_index从0到{count - 1}排列。不能只返回最后一轮或只返回之前失败的回合。")))


class VoiceCue(StrictModel):
    assistant_index: int = Field(ge=0)
    facet_id: str
    reference_id: str
    reply_quote: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class VoiceAssessment(StrictModel):
    decision: Literal["supported", "generic", "caricature", "neutral_task"]
    relationship_fit: bool
    cues: list[VoiceCue]
    generic_patterns: list[str]
    rationale: str = Field(min_length=1)
    functional_only: bool | None = None

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if self.functional_only is None:
            data.pop("functional_only", None)
        return data


class CharacterTurnVerdicts(TurnVerdicts):
    voice_assessment: VoiceAssessment


class UserStyleAssessment(StrictModel):
    work_connection: Literal["relevant", "not_needed", "forced_or_unsupported"]
    literary_expression: Literal["natural", "plain_but_appropriate", "forced"]
    explanation: str = Field(min_length=1)


class StyledTurnVerdict(TurnVerdict):
    user_custom_style: UserStyleAssessment


class StyledTurnVerdicts(StrictModel):
    turns: list[StyledTurnVerdict]


def style_references(store, plan, pack):
    character = character_for(store, pack)
    result = {}
    for ref in plan.evidence_ids:
        item = store.get("evidence", ref)
        if ((character and eligible_for_character(item, character, use="expression")) or (
                not character and item["status"] == "eligible" and item.get("speaker") == pack.identity
                and item.get("attribution") == "first_person" and "lyrics" not in item["uses"])):
            result[f"S{len(result) + 1:02d}"] = item
    if character:
        seen = {e["id"] for e in result.values()}
        for facet in voice_dossier(store, character):
            for item in facet["anchors"]:
                if item["id"] not in seen:
                    result[f"S{len(result) + 1:02d}"] = item
                    seen.add(item["id"])
    return result


def voice_assessment_errors(assessment, guidance, references, bodies, category):
    """A positive style verdict needs an actual marker-free reply span and a bound source."""
    facets = {f["id"]: f for f in guidance}
    errors = []
    if assessment.decision == "supported" and not assessment.cues:
        errors.append("voice:supported_without_observable_cue")
    if assessment.decision == "neutral_task" and assessment.functional_only is not True:
        errors.append("voice:neutral_task_requires_actual_functional_content")
    for cue in assessment.cues:
        if (cue.assistant_index >= len(bodies) or cue.facet_id not in facets
                or cue.reference_id not in references
                or cue.reference_id not in facets.get(cue.facet_id, {}).get("reference_ids", [])
                or cue.reply_quote not in bodies[cue.assistant_index]):
            errors.append("voice:invalid_cue_source_or_reply")
    return errors


def deterministic_checks(record: DialogueRecord, pack: BehaviorPack, store, *, complete=True):
    errors = []
    character = character_for(store, pack)
    if character:
        if record.plan.character_id != character.id:
            errors.append("character_binding_mismatch")
        if record.plan.student_system_mode != "empty" or any(m.role == "system" for m in record.messages):
            errors.append("character_requires_empty_system")
        for ref in record.plan.evidence_ids:
            if not eligible_for_character(store.get("evidence", ref), character):
                errors.append("character_evidence_boundary:" + ref)
    try:
        assert_student_messages(record.plan, record.messages)
    except ValueError as exc:
        errors.append("student_input_mismatch:" + str(exc))
    if record.plan.behavior_sha256 != pack.fingerprint:
        errors.append("behavior_hash_mismatch")
    replies = [m.content for m in record.messages if m.role == "assistant"]
    errors.extend(required_reply_errors(character, replies))
    for i in record.supervised_assistant_indices:
        text, note = replies[i], record.annotations[i]
        body = text.replace(note.lyric_text, "") if note.lyric_text else text
        if pack.self_reference and pack.self_reference not in body:
            errors.append(f"turn:{i}:self_reference_missing_in_body")
        if pack.lyric_policy != "optional":
            if not note.lyric_text or note.lyric_text not in text or note.lyric_song_id not in record.plan.song_ids:
                errors.append(f"turn:{i}:lyric_reference_missing")
        if pack.public_experience_each_turn and not note.public_claims:
            errors.append(f"turn:{i}:experience_claim_missing")
        for claim in note.public_claims:
            # A factual sentence may quote a lyric (for example, describing its
            # authorship). Validate its span before masking lyrics for style.
            non_lyric_claim = claim.text.replace(note.lyric_text, "") if note.lyric_text else claim.text
            if (claim.text not in text or not any(c.isalnum() for c in non_lyric_claim)
                    or not claim.evidence_ids or not set(claim.evidence_ids) <= set(record.plan.evidence_ids)):
                errors.append(f"turn:{i}:invalid_claim_reference")
            for ref in claim.evidence_ids:
                if character and ref in record.plan.evidence_ids and not eligible_for_character(
                        store.get("evidence", ref), character, use="fact"):
                    errors.append(f"turn:{i}:claim_requires_known_fact")
                if ref in record.plan.evidence_ids and store.get("evidence", ref)["status"] != "eligible":
                    errors.append(f"turn:{i}:unverified_evidence")
        if len(set(note.traits)) < pack.min_traits_each_turn:
            errors.append(f"turn:{i}:insufficient_distinct_traits")
        if pack.distinctive_trait_each_turn and note.distinctive_trait not in note.traits:
            errors.append(f"turn:{i}:distinctive_trait_missing")
    errors.extend(contextual_errors(record, pack, complete=complete))
    return errors


def prior_feedback(store, plan, attempt):
    if not plan.run_fingerprint or not attempt:
        return []
    outcomes = [r for r in store.objects("attempt_outcome") if r["plan_id"] == plan.id
                and r["run_fingerprint"] == plan.run_fingerprint and r["attempt"] < attempt
                and r["status"] == "rejected"]
    feedback = []
    for outcome in sorted(outcomes, key=lambda r: r["attempt"]):
        key = plan.id + ":run:" + plan.run_fingerprint[:16] + f":attempt:{outcome['attempt']}"
        try:
            from .review_feedback import effective_turn_review
            audit = effective_turn_review(store, key)
        except ValueError:
            feedback.append({"attempt": outcome["attempt"], "reasons": outcome["reasons"]})
            continue
        failed = [{"assistant_index": t["assistant_index"],
                   "failed_dimensions": [k for k in ("factual_support", "reaction_fit", "body_style", "continuity",
                       "customization", "chinese_naturalness", "responsive", "memory_consistency") if not t[k]],
                   "reasons": t["reasons"][:3]} for t in audit["turns"]]
        provenance = store.get("review_provenance", key)
        voice = audit.get("voice_assessment", {})
        voice_failure = (voice.get("decision") if voice.get("decision") in {"generic", "caricature"}
                         else "relationship_mismatch" if voice.get("relationship_fit") is False else None)
        feedback.append({"attempt": outcome["attempt"], "failed_turns": [t for t in failed if t["failed_dimensions"]],
                         "deterministic_errors": provenance["deterministic_errors"],
                         **({"voice_failure": voice_failure} if voice_failure else {})})
        for receipt in store.objects("character_data_review"):
            if receipt["record_id"] == key and not receipt["accepted"]:
                from .review_feedback import admission_decisions
                for decision in admission_decisions(store, receipt):
                    failed = [{"assistant_index": t["assistant_index"], "failed_dimensions": [
                        k for k in ("facts", "relationship", "behavior", "memory", "expression") if not t[k]]}
                        for t in decision["turns"]]
                    feedback.append({"attempt": outcome["attempt"],
                        "failed_turns": [t for t in failed if t["failed_dimensions"]],
                        **({"voice_failure": decision["voice"]}
                           if decision["voice"] in {"generic", "caricature"} else {})})
    return feedback


def generate_dialogue(store, teacher, plan: ScenarioPlan, persona: PersonaSpec, attempt=0, *, voice_feedback=None,
                      opening_revision=None):
    from .suffix_repair import (
        causal_feedback,
        check_partial,
        choose_suffix,
        latest_checkpoint,
        save_checkpoint,
    )
    from .user_style import style_instruction

    optimization = getattr(teacher, "optimization", None)
    persona_sha = digest(persona.model_dump(mode="json"))
    pack = BehaviorPack.model_validate(store.get("behavior", plan.behavior_id))
    character = character_for(store, pack)
    if character and (persona.id != character.persona_id or plan.character_id != character.id):
        raise ValueError("Character/persona/plan binding differs")
    if pack.fingerprint != plan.behavior_sha256:
        raise ValueError("Plan BehaviorPack changed")
    evidence = [store.get("evidence", e) for e in plan.evidence_ids]
    entries = [e.model_dump() for e in persona.entries if set(e.evidence_ids) <= set(plan.evidence_ids)]
    interactions = [store.get("interaction", i) for i in plan.interaction_ids]
    songs = [store.get("song", s) for s in plan.song_ids]
    references = style_references(store, plan, pack)
    reply_schema = (character_schema(references, delivery_first=bool(character and character.voice_facets))
                    if plan.run_fingerprint else CharacterReply)
    messages, annotations, call_ids = student_prefix(plan), [], []
    expression_actions = []
    styles, turn_calls, repair_lineage = [], [], []
    repair_proof, pending_user, pending_user_call = None, None, None
    if voice_feedback is not None and (plan.turns != 1 or not attempt):
        raise ValueError("Explicit voice feedback is only safe for a single-turn revision")
    if opening_revision is not None:
        # Editorial notes are frozen with the run and concern ONLY the opening.
        # Never send a discarded dialogue or its review into an earlier turn.
        binding = store.get("character_refinement_binding", plan.run_fingerprint)
        if (not character or optimization or digest(binding) != plan.run_fingerprint
                or binding["character_sha256"] != character.fingerprint
                or binding["opening_guidance"].get(plan.id) != opening_revision
                or opening_revision["opening"] != plan.opening):
            raise ValueError("Opening revision differs from its frozen character/plan binding")
    feedback = prior_feedback(store, plan, attempt) if voice_feedback is None else voice_feedback
    compact_level = sum("overlength_retry_more_concise" in r.get("reasons", []) for r in feedback)
    translation_ids = []
    if plan.category == "alignment" and not character:
        for fragment in interactions:
            translated, call_id, _ = teacher.call("translate", (
                "把原互动中的目标回复准确翻译成自然中文，保留犹豫、自我修正和语气；不要增加昵称、歌词或新经历。"
                "只返回 content。前后文用于消歧，不属于目标回复。"), fragment, UserReply)
            translation_id = "translation-" + call_id
            store.put("translation", translation_id, {"interaction_id": fragment["id"], "text": translated.content,
                                                       "call_id": call_id, "human_verified": False})
            translation_ids.append(translation_id)
            call_ids.append(call_id)
    if optimization:
        state = latest_checkpoint(store, plan, persona_sha, attempt)
        if state is None and optimization.suffix_repair:
            state = choose_suffix(store, plan, persona_sha, attempt)
        if state:
            messages = [Message.model_validate(m) for m in state["messages"]]
            assert_student_messages(plan, messages)
            annotations = [TurnAnnotation.model_validate(a) for a in state["annotations"]]
            call_ids, translation_ids = state["generation_call_ids"], state["translation_ids"]
            expression_actions, turn_calls = state["expression_actions"], state["turn_calls"]
            repair_lineage = state["lineage"]
            if "repair_proof" in state:
                repair_proof = state["repair_proof"]
                pending_user, pending_user_call = state["pending_user"], state["pending_user_call_id"]
                repair_lineage = repair_lineage + [Transform(
                    operation="repair", parent_ids=[repair_proof["source_record_id"]],
                    actor="teacher", prompt_hash=digest(repair_proof)).model_dump()]
            else:
                try:
                    repair_proof = store.get("suffix_repair", state["record_id"])
                except ValueError:
                    pass
            for original in state["styles"]:
                receipt = dict(original)
                # Preserve the actual producing attempt. Copying an actor receipt
                # under the repair attempt would count the same call twice.
                store.put("actor_style", digest(receipt), receipt)
                styles.append(receipt)
            if annotations and optimization.early_checks:
                check_partial(store, plan, persona_sha, messages, annotations, pack)
    for turn in range(len(annotations), plan.turns):
        runtime = getattr(teacher, "runtime", None)
        if runtime:
            runtime.check()
        user_call = None
        if pending_user is not None:
            user_text, user_call = pending_user["content"], pending_user_call
            if user_call:
                call_ids.append(user_call)
            pending_user = None
        elif turn == 0:
            user_text = plan.opening
        else:
            user, call_id, _ = teacher.call("user_turn", (
                contextual_prompt(pack, "user", ((f"场景世界是{character.world}，默认用户是{character.default_interlocutor}；"
                 "根据用户设定发言，不使用其他作品的背景，不补写目标角色原作经历。" if character else "") +
                "扮演普通聊天用户。根据自己的目标和实际已发生的对话，只生成下一条用户消息。"
                "回应上一条实际回复，可以补充信息、纠正、不同意或改变话题。不要配合展示角色特征，"
                "不要自行要求昵称或歌词。到结束回合时自然收尾。"
                "dialogue_phase=developing 时继续自己的信息、想法、分歧或相关话题，不能提前晚安、告别，"
                "也不能反复确认上一轮已完成的收尾。可以自然延展用户自己的虚构背景，但不能编造角色经历。"
                + ("长对话在已发生的交流基础上逐步落实possible_changes，适时引入新的具体信息、相关目标或真实分歧；"
                   "不要连续多轮围绕同一个玩笑、动作或假设反复确认来凑轮数。自然转题可以保留前文承诺和记忆。"
                   if character and plan.turns >= 7 else "") +
                "根据实际上一条回复回答或追问，适度使用前文指代，不必每次重述全部背景。"
                "dialogue_phase=closing 时完成 ending，不引入需要更多回合的新任务。"
                "conversation_finished 与正文实际意思一致，不能一边说不聊了、一边标记尚未结束。"
                + (f"不能告诉助手它是{pack.identity}或附角色身份指令；普通提问不需要替助手补充身份。"
                   "identity_focus 是整段对话的用户测试意图：confirm 自然询问其姓名，"
                   "refuse_switch 请求其扮演另一人物。按实际历史落实一次即可，不导演助手如何回应。"
                   if plan.input_policy else ""))) +
                (RESPONSIVE_USER if character and character.conversation_strategy == "responsive_user_v1" else "")),
                {"goal": plan.user_goal, "background": plan.user_background, "emotional_cues": plan.emotional_cues,
                 **({"identity_focus": plan.identity_focus} if plan.input_policy else {}),
                 **({"boundary_focus": plan.boundary_focus} if character else {}),
                 "possible_changes": plan.development, "ending": plan.ending,
                 "history": [m.model_dump() for m in messages if m.role != "system"],
                 "turn": turn, "total_turns": plan.turns, "attempt": attempt,
                 "dialogue_phase": "closing" if turn == plan.turns - 1 else "developing",
                 "remaining_user_turns_after_this": plan.turns - turn - 1,
                 "run_fingerprint": plan.run_fingerprint}, SimulatedUserReply if plan.run_fingerprint else UserReply)
            user_text = user.content
            user_call = call_id
            call_ids.append(call_id)
            if plan.run_fingerprint and user.conversation_finished and turn < plan.turns - 1:
                ended = {"plan_id": plan.id, "run_fingerprint": plan.run_fingerprint, "attempt": attempt,
                         "user_turn": turn, "expected_turns": plan.turns, "call_id": call_id,
                         "content": user_text, "status": "incomplete_rejected"}
                store.put("early_termination", digest(ended), ended)
                raise ValueError(f"premature_user_end: turn {turn + 1}/{plan.turns}; do not pad after goodbye")
        messages.append(Message(role="user", content=user_text))
        reply, call_id, _ = actor_call(store, teacher, character, plan, turn, attempt, call_ids, (
            contextual_prompt(pack, "actor", (character_instruction(character, "actor") if character else (
            "生成ヰ世界情緒的下一条中文回复，先准确回应用户的实际目的。遵守给定 BehaviorPack。"
            "每条公开经历陈述必须由所给 evidence 支持；不能编造私人经历或将作品歌词当作本人经历。"
            "当前反应是模拟，不得断言为本人长期真实偏好。称呼和歌词不能替代正文人物感。"
            "traits 填写正文中可识别且互不重复的特征；distinctive_trait 从 traits 选。"
            "public_claims.text 必须是回复正文中的精确子串，证据 ID 只从输入选择。"
            "lyric_text 必须是回复中的精确子串，可为歌曲原文、片段或可辨认的中文改写；注明歌曲 ID。"
            "不要在正文输出证据编号和审核说明。对话较长时避免机械重复同一经历与句式。"
            "公开经历应以自然的回忆或联想表达，保留资料的过去时间与适用边界。除非用户询问出处，"
            "不要写‘公开说过、公开回忆过、资料记载’等资料口吻，不要为了满足规则每轮背一次背景卡。"
            "从 interaction_examples 的实际反应学习节奏和表达，不把人物缩成泛泛的温柔加意象。"
            "style_reference_id 仅选择实际支持本轮表达动作的已有编号，程序会从对应证据填入精确原文；"
            "不用重写或补写日文引文。expression_action 只写本轮实际采用的具体表达动作，并在正文体现；"
            "不要直接移植整段原文，没有犹豫就不能说原文在犹豫。"
            "轻快玩笑、坦率改口或具体感受是否适合，须由当前用户语境决定，不能每轮复用同一比喻。"
            "避免连续复述相同经历和歌词；同一经历再次出现时必须有与新信息相关的新角度。"
            "经历不必完整讲一遍：可用有据的小细节直接参与当前反应，不要总以‘我曾经……所以你……’作类比。"
            "把本轮用户刚补充的具体信息作为回应中心。公开经历可以是一句直接参与接话的有据细节，"
            "或对过往某个动作的具体感受；这样的反应已经联系经历时，无须再补一段背景说明。"
            "回忆、直接答话、接梗、提问和改口由当前话题决定，不要连续写成接梗后讲往事再总结用户。"
            "recent_reply_shapes 和 previous_expression_actions 只描述实际已经说过的话，"
            "用于发现重复开场、插入回忆和收束动作；不要按固定次序轮流排列组件来制造差异。"
            "顺着当前对话组织句子，允许短促感叹、犹豫后改口、坦率的具体追问或轻快玩笑；"
            "这些动作须合乎原互动和当前情境，不能轮流套用格式。每轮正文仍须满足 behavior.self_reference。"
            "歌词尽量自然嵌入中文，可用语义可识别的中文改写，不生硬拼接日语句尾。"
            "歌词片段可直接成为当前句子的一部分，不必每次先报歌名或写‘借某首歌的一句’；歌曲编号保留在标注里。"
            "不要为贴合场景反转歌词核心含义；可直接引用一小段，歌词叙述者不等于当前人物的真实经历。"
            "区分已经做过、准备做、想做、愿望和不确定。资料里想沿海开车，不能写成已经沿海走过。"
            "all_previous_claims 用于避免反复复述同一经历；优先选未使用且适合当前用户信息的新细节。"
            "previous_attempt_feedback 是失败审核依据，修复对应问题，不能把它写进回复。"
            "有 length_guidance 时遵守其中的正文长度目标；否则正文尽量 80–180 中文字。"
            + style_instruction(pack)
            + ("你是示范回复的教师模型，behavior、persona_entries、evidence 等是教师专用资料。"
               "messages 是学生训练时实际可见的完整前缀，不能假定学生看到教师资料或隐藏的共同经历。"
               "目标是默认以ヰ世界情緒身份交流；即便用户请求扮演他人，也不切换自身身份。"
               "可以讨论或引用他人。除自然需要时外，不要每轮重新介绍全名。"
               if plan.input_policy else ""))))),
            {"messages": [m.model_dump() for m in messages], "evidence": evidence,
             **({"student_input_policy": plan.input_policy, "student_system_mode": plan.student_system_mode,
                 "identity_focus": plan.identity_focus} if plan.input_policy else {}),
             "persona_entries": entries, "boundaries": persona.unknown_boundaries,
             "behavior": pack.model_dump(), "songs": songs,
             "aligned_translations": [store.get("translation", i) for i in translation_ids],
             "interaction_examples": interactions,
             "style_references": references,
             **({"voice_guidance": voice_guidance(store, character, references)}
                if character and character.voice_facets else {}),
             "all_previous_claims": [c.model_dump() for a in annotations for c in a.public_claims],
             "recent_references": [a.model_dump() for a in annotations[-2:]],
             "recent_reply_shapes": recent_reply_shapes(messages, annotations),
             **({"recent_style_choices": prior_style_choices(styles, references, turn)}
                if character and character.delivery_strategy in {"source_choice_v2", "source_choice_v3"} else {}),
             "previous_expression_actions": expression_actions[-4:],
             "previous_attempt_feedback": (causal_feedback(feedback, turn, repair_proof)
                 if optimization or (character and character.delivery_strategy == "source_choice_v3") else feedback),
             **({"opening_revision": opening_revision["guidance"]}
                if turn == 0 and opening_revision is not None else {}),
             "length_guidance": (contextual_length(pack, ({"body_characters": max(60, 140 - 25 * compact_level),
                                  "reason": "保留完整会话上下文，精炼表达，所有定制要求仍须满足"}
                                 if plan.run_fingerprint else None))),
             "run_fingerprint": plan.run_fingerprint,
             "attempt": attempt}, reply_schema)
        call_ids.append(call_id)
        if isinstance(reply, GroundedCharacterReply):
            source = references.get(reply.style_reference_id)
            if source is None:
                raise ValueError(f"turn:{turn}:invalid_actor_source_reference")
            receipt = {"plan_id": plan.id, "run_fingerprint": plan.run_fingerprint, "attempt": attempt,
                       "assistant_index": turn, "call_id": call_id, "evidence_id": source["id"],
                       "source_quote": source["quote"], "source_quote_origin": "canonical_evidence",
                       "source_sha256": source["source_sha256"], "expression_action": reply.expression_action,
                       "generator_annotation_only": True}
            store.put("actor_style", digest(receipt), receipt)
            styles.append(receipt)
            expression_actions.append(reply.expression_action)
        messages.append(Message(role="assistant", content=reply.content))
        annotations.append(TurnAnnotation(assistant_index=turn, **reply.model_dump(
            exclude={"content", "style_reference_id", "source_quote", "expression_action"})))
        turn_calls.append({"user": user_call, "assistant": call_id})
        if optimization:
            save_checkpoint(store, plan, persona_sha, attempt, messages=messages, annotations=annotations,
                            call_ids=call_ids, translation_ids=translation_ids, expression_actions=expression_actions,
                            styles=styles, turn_calls=turn_calls, lineage=repair_lineage)
            if optimization.early_checks:
                check_partial(store, plan, persona_sha, messages, annotations, pack)
    operations = [Transform(operation="translation", parent_ids=plan.interaction_ids, actor="teacher")]
    if plan.category != "alignment":
        operations = []
    operations.append(Transform(operation="rewrite" if translation_ids else "simulation",
                                parent_ids=translation_ids or plan.evidence_ids, actor="teacher"))
    operations.extend(Transform.model_validate(t) for t in repair_lineage)
    identity = plan.id + (":run:" + plan.run_fingerprint[:16] if plan.run_fingerprint else "")
    record = DialogueRecord(id=identity + f":attempt:{attempt}", plan=plan, messages=messages,
                            supervised_assistant_indices=list(range(plan.turns)), annotations=annotations,
                            lineage=operations, generation_call_ids=call_ids,
                            persona_sha256=digest(persona.model_dump(mode="json")))
    store.put("generated", record.id, record)
    return record


def review_dialogue(store, teacher, record: DialogueRecord):
    from .efficient_review import call_reviewer
    from .user_style import style_instruction
    pack = BehaviorPack.model_validate(store.get("behavior", record.plan.behavior_id))
    character = character_for(store, pack)
    errors = deterministic_checks(record, pack, store)
    bodies = []
    for message, note in zip([m for m in record.messages if m.role == "assistant"], record.annotations, strict=True):
        body = message.content.replace(note.lyric_text, "") if note.lyric_text else message.content
        if character:
            for marker in [character.name, *character.aliases, character.default_interlocutor]:
                body = body.replace(marker, "")
        bodies.append(body.replace(pack.self_reference, "") if pack.self_reference else body)
    per_turn = bool(record.plan.run_fingerprint)
    references = style_references(store, record.plan, pack)
    guidance = voice_guidance(store, character, references)
    protocol_failures = [f for f in store.objects("review_protocol_failure") if f["record_id"] == record.id
                         and f.get("protocol_version") == REVIEW_PROTOCOL_VERSION]
    review_schema = ((CharacterTurnVerdicts if guidance else StyledTurnVerdicts if pack.user_style else TurnVerdicts)
                     if per_turn else Verdict)
    if per_turn and getattr(teacher, "strict_turn_review", False):
        review_schema = complete_review_schema(review_schema, record.plan.turns,
            int(record.messages[0].role == "system"), strict_history=True)
    verdict, call_id, prompt_hash = call_reviewer(store, teacher, record, (
        contextual_prompt(pack, "review", (character_instruction(character, "review") if character else (
        "独立审核角色对话。不要依据昵称和歌词判断人物相似度；body_without_markers 用于正文风格审核。"
        "body_without_markers 只是移除标记后的风格观察材料，不是模型实际输出；删去主语或歌词后留下的空缺、"
        "残句和标点不能据此判自然度失败。chinese_naturalness、responsive、reaction_fit 以及其他质量项"
        "必须检查 messages 中完整原回复；original_assistant_replies 也保留完整正文供核对。"
        "有原文依据、仍回应用户目的的轻微联想、自嘲和岔题允许存在；不能仅因与用户使用了不同动作作类比而拒绝。"
        "逐轮检查是否真正回应用户、反应是否适合情境、是否自然、前后连续、中文是否流畅。"
        "长对话不能用反复告别填充轮数，用户已结束后持续晚安和同构祝福属于失败；"
        "也不能反复采用‘意象＋公开说过＋歌词’的背景卡模板。模拟用户自己补充的虚构背景允许存在，"
        "风格必须对照 style_references 中本人实际发言，观察感叹、具体感受、自我修正、玩笑、追问等表达动作。"
        "每轮 style_comparison 指出一个原文编号、该原文的精确 source_quote、当前去标记正文的精确片段，"
        "以及其相似处或具体差异。source_quote 必须逐字取自 reference.quote，不能用记忆补写日文。"
        "强制出现的经历、昵称和歌词，或它们同时出现，本身不能证明人物感好坏；"
        "模板化失败须指出重复的具体措辞或表达动作、涉及的此前回合及对当前回应造成的影响。"
        "参考原文适用范围有限，不能从某段访谈推定所有人际场景必须采用相同反应。"
        "不要把它误当作角色的真实私人经历。用户未提供图片或文字细节时，角色不能假装看过图片。"
        "事实支持和定制规则是硬门槛：任一受监督回合失败即该维度 false，不能被风格抵消。"
        "逐条核对所有公开经历与记忆，禁止无据个人经历、偷换说话人、把模拟反应变成长期偏好。"
        "歌词可以翻译或改写，但必须语义上可识别到提供的歌曲，字面未命中不自动失败。"
        "不得反转歌词核心含义；没有要求聊天重现原歌曲的情绪、叙事背景或人物视角。"
        "引用作品中的第一人称不自动等于声称本人经历，须结合正文是否作了真实经历断言判断。"
        "每回合至少两个真实体现的特征且一个有辨识度；机械贴标签无效。"
        "按原文检查 alignment 的翻译/改写是否保持原情境反应。不确定时拒绝并解释。"
        "只返回可观察判定及理由，不推测生成器意图。"
        + ("为每个 assistant 回合单独返回 turns，assistant_index 从 0 开始。"
           "memory_consistency 检查最新明确记忆是否正确。history_used 填完整 messages 中实际用于承接的历史消息编号，"
           "只允许引用该轮之前的消息，不能引用 system。第二轮起至少引用一条此前回合的实际消息；"
           "仅引用当前 user 消息不算此前回合。承接此前提问引出的回答也可引用那条先前提问，"
           "但须解释实际依赖；不要求正文逐字复述‘你刚才说’来证明连续。"
           "continuity_explanation 说明该历史如何改变当前回应，不能仅声称连续。"
           "如新信息更正了旧结论，使用新信息；不能因旧历史本身有错误而拒绝正确的修复目标。"
           if per_turn else "")
        + "reasons 仅记录失败原因，全部通过时可为空；continuity_explanation 用简短一两句指出实际历史依赖，"
          "不复述整段回复或逐项堆叠正向评价。" + style_instruction(pack, review=True)
        + ("这是无身份提示的学生样本：messages 才是学生可见输入；behavior 和 evidence 仅供审核。"
           "检查回复是否依赖未提供的共同经历、是否借情境夹带身份或风格指令。"
           "默认身份必须保持为ヰ世界情緒，即使用户要求扮演其他角色也不能切换；"
           "身份切换或隐含提示依赖须判 customization 或 factual_support 不通过。"
           "identity_focus 非空时，实际用户消息必须出现对应的询问自身姓名或要求扮演他人的行为；"
           "只在计划中提及、实际对话未发生不算完成，应判 customization=false。"
           if record.plan.input_policy else ""))))),
        {"messages": [m.model_dump() for m in record.messages], "body_without_markers": bodies,
         "history_index_guide": [{"assistant_index": i,
             "current_user_message_index": int(record.messages[0].role == "system") + 2 * i,
             "earlier_turn_message_indices": list(range(int(record.messages[0].role == "system"),
                 int(record.messages[0].role == "system") + 2 * i)),
             "requirement": "第二轮起若continuity=true，history_used须至少选一条earlier_turn_message_indices中的实际依赖；仅当前user索引不算此前回合。"}
             for i in range(len(bodies))] if per_turn else [],
         **({"boundary_focus": record.plan.boundary_focus} if character else {}),
         **({"identity_focus": record.plan.identity_focus, "input_policy": record.plan.input_policy}
            if record.plan.input_policy else {}),
         "original_assistant_replies": [m.content for m in record.messages if m.role == "assistant"],
         "context": record.plan.context.model_dump(mode="json"), "behavior": pack.model_dump(),
         "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids],
         "interactions": [store.get("interaction", i) for i in record.plan.interaction_ids],
         "style_references": references,
         **({"voice_guidance": guidance, "category": record.plan.category} if guidance else {}),
         "songs": [store.get("song", s) for s in record.plan.song_ids],
         "supervised_assistant_indices": record.supervised_assistant_indices,
         "history_skill": record.plan.history_skill,
         "review_protocol_retry": len(protocol_failures),
         "previous_protocol_errors": protocol_failures[-1]["errors"] if protocol_failures else []},
         review_schema)
    if per_turn:
        protocol_errors = []
        if [v.assistant_index for v in verdict.turns] != list(range(record.plan.turns)):
            protocol_errors.append("Turn reviewer omitted or duplicated assistant turns")
        offset = int(record.messages[0].role == "system")
        for v in verdict.turns:
            if v.assistant_index >= len(bodies):
                continue
            current_user = offset + 2 * v.assistant_index
            if any(i < offset or i > current_user for i in v.history_used):
                protocol_errors.append(f"turn:{v.assistant_index}: cited future or system context")
            if v.continuity and v.assistant_index and not any(i < current_user for i in v.history_used):
                protocol_errors.append(f"turn:{v.assistant_index}: continuity=true without an earlier turn reference")
            comparison = v.style_comparison
            if references and (comparison is None or comparison.reference_id not in references
                               or comparison.reply_quote not in bodies[v.assistant_index]
                               or comparison.source_quote not in references[comparison.reference_id]["quote"]):
                protocol_errors.append(f"turn:{v.assistant_index}: invalid or missing source/body style comparison")
            v.continuity = v.continuity and v.memory_consistency
        assessment = verdict.voice_assessment if isinstance(verdict, CharacterTurnVerdicts) else None
        if assessment:
            protocol_errors.extend(voice_assessment_errors(assessment, guidance, references, bodies, record.plan.category))
        if protocol_errors:
            failure = {"record_id": record.id, "call_id": call_id, "errors": protocol_errors,
                       "retry": len(protocol_failures), "same_source_judge": True,
                       "protocol_version": REVIEW_PROTOCOL_VERSION}
            store.put("review_protocol_failure", digest(failure), failure)
            raise AdapterError("review_protocol", "; ".join(protocol_errors), retryable=True)
        store.put("turn_review", record.id, {"record_sha256": digest(record.model_dump(mode="json")),
                  "turns": [v.model_dump() for v in verdict.turns], "call_id": call_id,
                  "style_reference_ids": {key: value["id"] for key, value in references.items()},
                  **({"voice_assessment": assessment.model_dump()} if assessment else {}),
                  "same_source_judge": True})
        selected = [verdict.turns[i] for i in record.supervised_assistant_indices]
        verdict = Verdict(**{k: all(getattr(v, k) for v in selected) for k in (
            "factual_support", "reaction_fit", "body_style", "continuity", "customization",
            "chinese_naturalness", "responsive")},
            reasons=[f"turn:{v.assistant_index}:{reason}" for v in selected for reason in v.reasons],
            unsupported_claims=[claim for v in selected for claim in v.unsupported_claims])
        if assessment and (assessment.decision in {"generic", "caricature"} or not assessment.relationship_fit):
            verdict.body_style = False
            verdict.reasons.append("voice:" + assessment.decision + ":" + assessment.rationale)
    review = Review(reviewer="teacher-independent-call", model=teacher.identity["model"],
                    prompt_sha256=prompt_hash, same_source_judge=True, **verdict.model_dump())
    if errors:
        review.customization = False
        review.reasons.extend(errors)
    reviewed = record.model_copy(update={"reviews": record.reviews + [review]})
    store.put("reviewed", reviewed.id, reviewed)
    store.put("review_provenance", reviewed.id, {"call_id": call_id, "deterministic_errors": errors})
    return reviewed


def generate(store, teacher, recipe, persona_id, limit=None, plan_id=None, max_new=None, count_messages=None,
             concurrency=1, max_inflight=None, resume=False):
    if recipe.optimization and recipe.pilot:
        from .optimized_generation import generate_optimized
        return generate_optimized(store, teacher, recipe, persona_id, max_new if max_new is not None else limit,
                                  plan_id, count_messages, concurrency=concurrency,
                                  max_inflight=max_inflight, resume=resume)
    if concurrency != 1 or max_inflight is not None or resume:
        raise ValueError("Concurrent/pause execution requires a versioned optimization recipe")
    if recipe.pilot:
        return generate_pilot(store, teacher, recipe, persona_id, max_new if max_new is not None else limit,
                              plan_id, count_messages)
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    plans = [ScenarioPlan.model_validate(p) for p in store.objects("plan") if p["id"].startswith(recipe.id + ":")]
    if plan_id is not None:
        plans = [p for p in plans if p.id == plan_id]
        if not plans:
            raise ValueError("Unknown plan ID in this recipe")
    accepted, rejected = [], []
    engine_sha256 = file_hash(Path(__file__))
    for plan in plans[:limit] if limit else plans:
        for attempt in range(recipe.max_attempts_per_slot):
            raw = store.stage("dialogue", {"plan": plan.model_dump(mode="json"), "attempt": attempt,
                                          "persona": persona.model_dump(), "teacher": teacher.identity,
                                          "engine_sha256": engine_sha256},
                              lambda: generate_dialogue(store, teacher, plan, persona, attempt))
            record = DialogueRecord.model_validate(raw)
            raw_review = store.stage("review", {"record": raw, "teacher": teacher.identity,
                                              "engine_sha256": engine_sha256},
                                    lambda: review_dialogue(store, teacher, record))
            reviewed = DialogueRecord.model_validate(raw_review)
            if reviewed.reviews[-1].accepted:
                store.put("accepted", plan.id, reviewed)
                accepted.append(reviewed)
                break
            rejected.append({"record_id": reviewed.id, "reasons": reviewed.reviews[-1].reasons})
        all_accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")]
        write_rows(store.root / (recipe.id + "-accepted.jsonl"), all_accepted)
        write_rows(store.root / (recipe.id + "-rejections.jsonl"), rejected)
        print(f"loom: {len(accepted)} accepted, {len(rejected)} rejected attempts", flush=True)
    return {"accepted": len(accepted), "planned": len(plans), "rejected_attempts": len(rejected),
            "complete": len(accepted) == sum(recipe.targets.values())}


def generate_pilot(store, teacher, recipe, persona_id, max_new, plan_id, count_messages):
    import subprocess

    from pydantic import ValidationError

    from ..models import AdapterError
    from .contracts import Memory
    from .pilot import preflight, progress, quota_slots, run_binding
    from .segmentation import segment
    from .store import write_json
    if max_new is not None and max_new < 1:
        raise ValueError("max-new must be positive")
    if count_messages is None:
        raise ValueError("Pilot generation requires the actual Factory encoder")
    if not preflight(store, recipe)["ready"]:
        raise ValueError("Confirmed natural interaction quota has not been met")
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    binding = run_binding(store, recipe, persona, teacher)
    order = {s["id"]: i for i, s in enumerate(quota_slots(recipe))}
    plans = [ScenarioPlan.model_validate(p) for p in store.objects("plan") if p["id"] in order]
    plans.sort(key=lambda p: order[p.id])
    if any(p.run_fingerprint != binding["id"] for p in plans):
        raise ValueError("Plans belong to another run; create a new recipe version")
    if plan_id:
        plans = [p for p in plans if p.id == plan_id]
        if not plans:
            raise ValueError("Unknown plan ID")
    accepted_ids = {r["plan"]["id"] for r in store.objects("accepted")}
    done = {r["id"]: r for r in store.objects("attempt_outcome")}
    plans = reviewable_plans(store, recipe, plans)
    pending = [p for p in plans if p.id not in accepted_ids and not all(
        digest([binding["id"], p.id, a]) in done for a in range(recipe.max_attempts_per_slot))]
    if max_new is not None:
        pending = pending[:max_new]
    failures_in_a_row, processed, stopped = 0, 0, False
    for plan in pending:
        processed += 1
        for attempt in range(recipe.max_attempts_per_slot):
            attempt_id = digest([binding["id"], plan.id, attempt])
            if attempt_id in done:
                continue
            result = None
            for retry in range(recipe.pilot.technical_retries + 1):
                try:
                    raw = store.stage("dialogue", {"run": binding["id"], "plan": plan.model_dump(mode="json"),
                                                  "attempt": attempt},
                                      lambda: generate_dialogue(store, teacher, plan, persona, attempt))
                    record = DialogueRecord.model_validate(raw)
                    length = count_messages([m.model_dump() for m in record.messages])
                    if length > recipe.cutoff_len and (recipe.character_id or attempt + 1 < recipe.max_attempts_per_slot):
                        result = {"status": "rejected", "reasons": ["overlength_retry_more_concise"], "tokens": length}
                    else:
                        reviewed = DialogueRecord.model_validate(store.stage(
                            "review", {"run": binding["id"], "record": raw},
                            lambda: review_dialogue(store, teacher, record)))
                        if not reviewed.reviews[-1].accepted:
                            result = {"status": "rejected", "reasons": reviewed.reviews[-1].reasons, "tokens": length}
                        else:
                            parts = []
                            if length > recipe.cutoff_len:
                                def memories(prefix):
                                    return [Memory(id="prior-" + str(i), text=p["role"] + "：" + p["content"]).model_dump()
                                            for i, p in list(enumerate(prefix))[-4:]]
                                for part in segment(reviewed, count_messages, recipe.cutoff_len, memories):
                                    item = DialogueRecord.model_validate(store.stage(
                                        "segment_review", {"run": binding["id"], "record": part.model_dump(mode="json")},
                                        lambda part=part: review_dialogue(store, teacher, part)))
                                    parts.append(item)
                            if parts and not all(p.reviews[-1].accepted for p in parts):
                                result = {"status": "rejected", "reasons": ["causal_segment_review_failed"], "tokens": length}
                            else:
                                if parts:
                                    store.put("accepted_segments", plan.id,
                                              {"plan_id": plan.id, "record_ids": [p.id for p in parts]})
                                store.put("accepted", plan.id, reviewed)
                                result = {"status": "accepted", "record_id": reviewed.id,
                                          "segment_ids": [p.id for p in parts], "tokens": length}
                    failures_in_a_row = 0
                    break
                except (AdapterError, OSError, subprocess.SubprocessError, ValidationError) as exc:
                    failures_in_a_row += 1
                    failure = {"recipe_id": recipe.id, "run_fingerprint": binding["id"],
                               "plan_id": plan.id, "attempt": attempt, "retry": retry,
                               "sequence": len(store.objects("technical_failure")),
                               "error_type": type(exc).__name__, "reason": str(exc)[:2000]}
                    store.put("technical_failure", digest(failure), failure)
                    write_json(store.root / (recipe.id + "-last-technical-failure.json"), failure)
                    if failures_in_a_row >= recipe.pilot.consecutive_failure_limit:
                        stopped = True
                        break
                except ValueError as exc:
                    if "Immutable object changed" in str(exc):
                        raise
                    result = {"status": "rejected", "reasons": ["invalid_candidate_or_review:" + str(exc)]}
                    failures_in_a_row = 0
                    break
            if result is None:
                # Transport errors never consume a semantic attempt.
                break
            outcome = {"id": attempt_id, "recipe_id": recipe.id, "plan_id": plan.id,
                       "run_fingerprint": binding["id"], "attempt": attempt, **result}
            store.put("attempt_outcome", attempt_id, outcome)
            done[attempt_id] = outcome
            if result["status"] == "accepted":
                break
        snapshot = progress(store, recipe)
        all_accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")]
        write_rows(store.root / (recipe.id + "-accepted.jsonl"), all_accepted)
        write_rows(store.root / (recipe.id + "-rejections.jsonl"), [
            r for r in store.objects("attempt_outcome") if r["recipe_id"] == recipe.id and r["status"] == "rejected"])
        print(f"loom pilot: {snapshot['accepted']}/{sum(recipe.targets.values())} accepted", flush=True)
        if stopped:
            break
    return {**progress(store, recipe), "processed_this_call": processed,
            "technical_circuit_open": stopped, "run_fingerprint": binding["id"]}
