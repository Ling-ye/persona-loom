"""A single independent audit with the union of both historical protocols."""
from pydantic import Field, create_model

from ..models import digest
from .character import character_for, eligible_for_character
from .character_data_review import DataJudgment, audit_instruction, validate_judgment
from .efficiency import evidence_view, relevance
from .execution import ExecutionStopped

CRITERIA = ("factual_support", "reaction_fit", "body_style", "continuity", "customization",
            "chinese_naturalness", "responsive")


def independent_evidence(store, character, record, limit):
    # Rank from actual utterances, not generator claims, selected IDs or plans.
    query = "\n".join(m["content"] for m in record["messages"])
    facts = [e for e in store.objects("evidence") if e["split"] == record["plan"]["split"]
             and eligible_for_character(e, character, use="fact")]
    facts.sort(key=lambda e: (-relevance(query, e["meaning"] + e["quote"]), e["id"]))
    primary = record["plan"].get("primary_fact_id")
    if primary:
        facts.sort(key=lambda e: e["id"] != primary)
    return [evidence_view(e) for e in facts[:limit]]


def call_reviewer(store, teacher, record, instruction, data, schema, *, audit_round="primary"):
    if not getattr(teacher, "efficiency", None):
        return teacher.call("independent_review", instruction, data, schema)
    character = character_for(store, character_id=record.plan.character_id)
    audit_round = getattr(teacher, "audit_round", audit_round)
    raw = record.model_dump(mode="json")
    extended = create_model("UnifiedCharacterAudit", __base__=schema,
        admission=(DataJudgment, ...), needs_evidence=(bool, ...),
        evidence_gap=(str, Field(description="仅描述尚待检索的事实；没有缺口则为空")))
    clean = {**data, "audit_round": audit_round, "record_sha256": digest(raw),
             "protocol": "character-unified-audit/1",
             "interlocutor": record.plan.interlocutor,
             "scene_mode": record.plan.scene_mode,
             "style_view": [{**m, "content": m["content"]} for m in raw["messages"]]}
    for m in clean["style_view"]:
        for marker in [character.name, *character.aliases, character.default_interlocutor]:
            m["content"] = m["content"].replace(marker, "")
    if teacher.efficiency.version == "character-efficiency/2":
        clean["protocol"] = "character-full-audit/2"
    # These fields are never accepted as audit evidence.
    for key in ("previous_attempt_feedback", "delivery_choice", "recent_style_choices", "annotations"):
        clean.pop(key, None)
    for expansion in range(2):
        clean["evidence"] = independent_evidence(store, character, raw, 6 if expansion == 0 else 12)
        clean["retrieval_expansion"] = expansion
        audit_text = (instruction + audit_instruction(character)
            + "同时检查七项逐轮质量判据、记忆、原文对照和五项准入及总体人物感。"
              "所有判据必须全部满足；不能以名称或称呼代替风格。"
              "本次证据由审核器独立检索；若具体原作断言缺少所需上下文，标记needs_evidence并说明缺口，"
              "不得把检索缺失认定为角色必然不知道。用户已提供的临时信息及合理即时反应不需要原作证明。"
              "事实核查包括断言适用的事件：即使旧事有据，未经确认就把旧事细节写进用户的当前材料，"
              "也应判factual_support=false且admission事实维度不合格；正确引用旧事实不能抵消无依据的关联。")
        if teacher.efficiency.version == "character-efficiency/2":
            result, call, prompt = teacher.call("character_full_audit_v2",
                audit_text + "返回完整turns（七项质量、记忆和逐字原文对照）与admission.turns（五项准入及各自理由）。"
                "纯功能例外只适用于实际的事实核对、执行任务或简单确认，不等于凡含有任务的整段都属纯功能。"
                "对话若还持续表达自己的情绪或人际立场，须独立检查这些部分是否只是镜像复述用户情绪、"
                "泛化认同或同构共情；不能把这种附加表态用功能例外放行，也不能凭它计人物感支持。"
                "日常平静短答与有实际关系触发、选择变化的自然关心允许存在，不强求每轮表演。",
                clean, extended)
        else:
            result, call, prompt = teacher.call("character_unified_audit_v1",
                instruction + audit_instruction(character)
                + "同时返回turns（七项逐轮质量判据、记忆、原文对照）和admission（五项逐轮准入及总体人物感）。"
                  "两者独立判据必须全部满足；不能以名称或称呼代替风格。"
                  "本次证据由审核器独立检索；若具体原作断言缺少所需上下文，标记needs_evidence并说明缺口，"
                  "不得把检索缺失认定为角色必然不知道。用户已提供的临时信息及合理即时反应不需要原作证明。",
                clean, extended)
        if not result.needs_evidence:
            break
    else:
        store.put("evidence_gap", digest([record.id, call]), {
            "record_id": record.id, "call_id": call, "gap": result.evidence_gap, "status": "needs_evidence"})
        raise ExecutionStopped("needs_evidence:" + record.id)
    validate_judgment(result.admission, raw)
    if len(result.turns) != record.plan.turns:
        raise ValueError("Unified audit omitted turns")
    # A negative finding in either half rejects the candidate. It cannot disappear
    # while mapping the unified response to legacy Review/agent receipt formats.
    admission = result.admission
    for v, row in zip(result.turns, admission.turns, strict=True):
        if v.assistant_index != row.assistant_index:
            raise ValueError("Unified audit turn indices differ")
        failures = {"facts": "factual_support", "relationship": "reaction_fit",
                    "behavior": "reaction_fit", "memory": "memory_consistency", "expression": "body_style"}
        if not all(getattr(row, k) for k in failures):
            v.customization = False
            for key, target in failures.items():
                if not getattr(row, key):
                    setattr(v, target, False)
            v.reasons.append("admission:" + row.reason)
    if not admission.accepted:
        result.turns[-1].customization = False
        result.turns[-1].reasons.append("admission:" + admission.reason)
    legacy_pass = all(all(getattr(v, k) for k in CRITERIA) and v.memory_consistency
                      and not v.unsupported_claims for v in result.turns)
    if not legacy_pass:
        admission.accepted = False
        admission.reason += "; " + "; ".join(r for v in result.turns for r in v.reasons)
    receipt = {"record_id": record.id, "candidate_sha256": digest(raw), "call_id": call,
               "prompt_sha256": prompt, "input_sha256": digest(clean), "audit_round": audit_round,
               "protocol": clean["protocol"], "judgment": admission.model_dump(),
               "criteria": list(CRITERIA), "teacher": teacher.identity}
    store.put("unified_review", digest(receipt), receipt)
    return result, call, prompt


def requires_second_review(plan, policy):
    return (plan.get("turns", 0) >= 7 or bool(plan.get("boundary_focus"))
            or plan.get("interlocutor") == "stranger"
            or plan.get("identity_focus") == "refuse_switch"
            or int(digest(plan["id"])[:8], 16) % 100 < policy.ordinary_second_review_percent)


def admission_from_unified(store, teacher, recipe, record, authorization_id, audit_round):
    """Bind the completed review to the exact reviewed record, never human fields."""
    character = character_for(store, recipe=recipe)
    provenance = store.get("review_provenance", record["id"])
    matches = [r for r in store.objects("unified_review") if r["record_id"] == record["id"]
               and r["call_id"] == provenance["call_id"] and r["audit_round"] == "primary"]
    raw = {**record, "reviews": record["reviews"][:-1]}
    if len(matches) != 1 or matches[0]["candidate_sha256"] != digest(raw):
        raise ValueError("Unified audit is missing or belongs to a changed candidate")
    source = matches[0]
    result = DataJudgment.model_validate(source["judgment"])
    secondary = None
    if requires_second_review(record["plan"], teacher.efficiency):
        from copy import copy

        from .contracts import DialogueRecord
        from .generation import review_dialogue
        reviewer = copy(teacher)
        reviewer.audit_round = "risk-second"
        second_raw = {**raw, "id": raw["id"] + ":risk-second", "reviews": []}
        second = DialogueRecord.model_validate(store.stage("risk_second_review", {
            "record_sha256": digest(second_raw), "teacher": teacher.identity},
            lambda: review_dialogue(store, reviewer, DialogueRecord.model_validate(second_raw))))
        secondary = {"record_id": second.id, "sha256": digest(second.model_dump(mode="json")),
                     "accepted": second.reviews[-1].accepted}
        if not secondary["accepted"]:
            result.accepted = False
            result.reason += "; risk-second:" + "; ".join(second.reviews[-1].reasons)
    receipt = {"record_id": record["id"], "record_sha256": digest(record),
               "recipe_sha256": digest(recipe.model_dump(mode="json")), "character_sha256": character.fingerprint,
               "reviewer": "agent", "authorization_id": authorization_id, "scope": "data_admission",
               "call_id": source["call_id"], "prompt_sha256": source["prompt_sha256"],
               "input_sha256": source["input_sha256"], "teacher": teacher.identity,
               "independent_model": False, "human_review": False, "audit_round": audit_round,
               "protocol": source["protocol"], "second_review": secondary, **result.model_dump()}
    store.put("character_data_review", digest(receipt), receipt)
    return receipt
