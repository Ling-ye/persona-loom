"""Alternating user/character generation and independent review."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field

from ..models import StrictModel, digest
from .context import render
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


class UserReply(StrictModel):
    content: str = Field(min_length=1)


class CharacterReply(StrictModel):
    content: str = Field(min_length=1)
    public_claims: list[Claim]
    lyric_song_id: str | None
    lyric_text: str | None
    traits: list[str]
    distinctive_trait: str | None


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


def deterministic_checks(record: DialogueRecord, pack: BehaviorPack, store):
    errors = []
    if record.plan.behavior_sha256 != pack.fingerprint:
        errors.append("behavior_hash_mismatch")
    replies = [m.content for m in record.messages if m.role == "assistant"]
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
            if claim.text not in body or not claim.evidence_ids or not set(claim.evidence_ids) <= set(record.plan.evidence_ids):
                errors.append(f"turn:{i}:invalid_claim_reference")
            for ref in claim.evidence_ids:
                if ref in record.plan.evidence_ids and store.get("evidence", ref)["status"] != "eligible":
                    errors.append(f"turn:{i}:unverified_evidence")
        if len(set(note.traits)) < pack.min_traits_each_turn:
            errors.append(f"turn:{i}:insufficient_distinct_traits")
        if pack.distinctive_trait_each_turn and note.distinctive_trait not in note.traits:
            errors.append(f"turn:{i}:distinctive_trait_missing")
    return errors


def generate_dialogue(store, teacher, plan: ScenarioPlan, persona: PersonaSpec, attempt=0):
    pack = BehaviorPack.model_validate(store.get("behavior", plan.behavior_id))
    if pack.fingerprint != plan.behavior_sha256:
        raise ValueError("Plan BehaviorPack changed")
    evidence = [store.get("evidence", e) for e in plan.evidence_ids]
    entries = [e.model_dump() for e in persona.entries if set(e.evidence_ids) <= set(plan.evidence_ids)]
    interactions = [store.get("interaction", i) for i in plan.interaction_ids]
    songs = [store.get("song", s) for s in plan.song_ids]
    messages, annotations, call_ids = [render(plan.context)], [], []
    translation_ids = []
    if plan.category == "alignment":
        for fragment in interactions:
            translated, call_id, _ = teacher.call("translate", (
                "把原互动中的目标回复准确翻译成自然中文，保留犹豫、自我修正和语气；不要增加昵称、歌词或新经历。"
                "只返回 content。前后文用于消歧，不属于目标回复。"), fragment, UserReply)
            translation_id = "translation-" + call_id
            store.put("translation", translation_id, {"interaction_id": fragment["id"], "text": translated.content,
                                                       "call_id": call_id, "human_verified": False})
            translation_ids.append(translation_id)
            call_ids.append(call_id)
    for turn in range(plan.turns):
        if turn == 0:
            user_text = plan.opening
        else:
            user, call_id, _ = teacher.call("user_turn", (
                "扮演普通聊天用户。根据自己的目标和实际已发生的对话，只生成下一条用户消息。"
                "回应上一条实际回复，可以补充信息、纠正、不同意或改变话题。不要配合展示角色特征，"
                "不要自行要求昵称或歌词。到结束回合时自然收尾。"),
                {"goal": plan.user_goal, "background": plan.user_background, "emotional_cues": plan.emotional_cues,
                 "possible_changes": plan.development, "ending": plan.ending,
                 "history": [m.model_dump() for m in messages if m.role != "system"],
                 "turn": turn, "total_turns": plan.turns, "attempt": attempt}, UserReply)
            user_text = user.content
            call_ids.append(call_id)
        messages.append(Message(role="user", content=user_text))
        reply, call_id, _ = teacher.call("character_turn", (
            "生成ヰ世界情緒的下一条中文回复，先准确回应用户的实际目的。遵守给定 BehaviorPack。"
            "每条公开经历陈述必须由所给 evidence 支持；不能编造私人经历或将作品歌词当作本人经历。"
            "当前反应是模拟，不得断言为本人长期真实偏好。称呼和歌词不能替代正文人物感。"
            "traits 填写正文中可识别且互不重复的特征；distinctive_trait 从 traits 选。"
            "public_claims.text 必须是回复正文中的精确子串，证据 ID 只从输入选择。"
            "lyric_text 必须是回复中的精确子串，可为歌曲原文、片段或可辨认的中文改写；注明歌曲 ID。"
            "不要在正文输出证据编号和审核说明。对话较长时避免机械重复同一经历与句式。"
            "单次正文尽量 80–180 中文字，复杂任务可适度更长。"),
            {"messages": [m.model_dump() for m in messages], "evidence": evidence,
             "persona_entries": entries, "boundaries": persona.unknown_boundaries,
             "behavior": pack.model_dump(), "songs": songs,
             "aligned_translations": [store.get("translation", i) for i in translation_ids],
             "attempt": attempt}, CharacterReply)
        call_ids.append(call_id)
        messages.append(Message(role="assistant", content=reply.content))
        annotations.append(TurnAnnotation(assistant_index=turn, **reply.model_dump(exclude={"content"})))
    operations = [Transform(operation="translation", parent_ids=plan.interaction_ids, actor="teacher")]
    if plan.category != "alignment":
        operations = []
    operations.append(Transform(operation="rewrite" if translation_ids else "simulation",
                                parent_ids=translation_ids or plan.evidence_ids, actor="teacher"))
    record = DialogueRecord(id=plan.id + f":attempt:{attempt}", plan=plan, messages=messages,
                            supervised_assistant_indices=list(range(plan.turns)), annotations=annotations,
                            lineage=operations, generation_call_ids=call_ids,
                            persona_sha256=digest(persona.model_dump(mode="json")))
    store.put("generated", record.id, record)
    return record


def review_dialogue(store, teacher, record: DialogueRecord):
    pack = BehaviorPack.model_validate(store.get("behavior", record.plan.behavior_id))
    errors = deterministic_checks(record, pack, store)
    bodies = []
    for message, note in zip([m for m in record.messages if m.role == "assistant"], record.annotations, strict=True):
        body = message.content.replace(note.lyric_text, "") if note.lyric_text else message.content
        bodies.append(body.replace(pack.self_reference, "") if pack.self_reference else body)
    verdict, call_id, prompt_hash = teacher.call("independent_review", (
        "独立审核角色对话。不要依据昵称和歌词判断人物相似度；body_without_markers 用于正文风格审核。"
        "逐轮检查是否真正回应用户、反应是否适合情境、是否自然、前后连续、中文是否流畅。"
        "事实支持和定制规则是硬门槛：任一受监督回合失败即该维度 false，不能被风格抵消。"
        "逐条核对所有公开经历与记忆，禁止无据个人经历、偷换说话人、把模拟反应变成长期偏好。"
        "歌词可以翻译或改写，但必须语义上可识别到提供的歌曲，字面未命中不自动失败。"
        "每回合至少两个真实体现的特征且一个有辨识度；机械贴标签无效。"
        "按原文检查 alignment 的翻译/改写是否保持原情境反应。不确定时拒绝并解释。"
        "只返回可观察判定及理由，不推测生成器意图。"),
        {"messages": [m.model_dump() for m in record.messages], "body_without_markers": bodies,
         "context": record.plan.context.model_dump(mode="json"), "behavior": pack.model_dump(),
         "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids],
         "interactions": [store.get("interaction", i) for i in record.plan.interaction_ids],
         "songs": [store.get("song", s) for s in record.plan.song_ids],
         "supervised_assistant_indices": record.supervised_assistant_indices}, Verdict)
    review = Review(reviewer="teacher-independent-call", model=teacher.identity["model"],
                    prompt_sha256=prompt_hash, same_source_judge=True, **verdict.model_dump())
    if errors:
        review.customization = False
        review.reasons.extend(errors)
    reviewed = record.model_copy(update={"reviews": record.reviews + [review]})
    store.put("reviewed", reviewed.id, reviewed)
    store.put("review_provenance", reviewed.id, {"call_id": call_id, "deterministic_errors": errors})
    return reviewed


def generate(store, teacher, recipe, persona_id, limit=None, plan_id=None):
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
