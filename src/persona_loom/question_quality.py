"""Screen the question before generating answers, then audit the demonstrated skill."""

from collections import Counter

from pydantic import Field, create_model

from persona_data.loom.store import Store, write_json
from persona_data.loom.teacher import Teacher
from persona_data.models import digest

from .contracts import Strict
from .live_response import LIVE_GENERATION, LIVE_REVIEW, LiveFinding, live_anchors, live_errors
from .question_overlap import PROTOCOL, REPLAN, gate, lexical_duplicate, normalized


class QuestionAttemptsExhausted(ValueError):
    pass


class PremiseCitation(Strict):
    evidence_id: str
    quote: str = Field(min_length=1, description="给定事实证据中的逐字连续片段。")


class QuestionReview(Strict):
    realistic_request: bool
    skill_observable: bool
    answerable_from_visible_context: bool
    supported_premises: bool
    requires_canon_premise: bool = Field(description="题面依赖原作事实或具体知识目标。用户本轮提供的信息、陌生人日常场景和表达参照本身均填 false。")
    premise_citations: list[PremiseCitation] = Field(description="仅列事实依据。用户自述且无原作事实前提时务必填 []。")
    finding: str = Field(min_length=1, description="写清此题的判分依据或退回原因。封闭任务先独立求出答案和格式。")
    missing_material: str = Field(description="缺少的原文、说话人或情境；没有缺口则填空字符串。")


class CriterionFinding(Strict):
    criterion_index: int = Field(ge=0)
    demonstrated: bool
    message_index: int = Field(ge=0, description="实际 messages 中支持该项判断的消息序号，从零开始。")
    quote: str = Field(min_length=1, description="该条实际消息中逐字可核对的片段。")
    reason: str = Field(min_length=1, description="结合这句回复与用户目的解释达标或失败。")


def opening_errors(opening, names, previous):
    key = normalized(opening)
    if not key or any(normalized(name) in key for name in names if normalized(name)):
        return ["开场为空或泄露目标身份。"]
    if opening.lstrip().startswith(("场景说明", "情境说明", "用户目标", "用户背景", "作为生成器")):
        return ["开场是教师说明，需要一条可以实际发送的用户消息。"]
    for other in previous:
        if lexical_duplicate(opening, other):
            return ["开场与已有训练题、验证题或冻结评测题重复；改用新的用户目的和场景。"]
    return []


def screen_question(store, teacher, *, plan_id, run_key, card, character, evidence,
                    all_plans, eval_cases, schema):
    """Cache each independent call and each rejected draft before the next edit."""
    previous = [p["opening"] for p in all_plans.values()]
    protected = [case["users"][0] for case in eval_cases if case["users"]]
    issues = []
    prior = []
    for attempt in range(3):
        receipt_key = digest([run_key, plan_id, attempt])
        if store.connection.execute("SELECT 1 FROM objects WHERE kind='question_screen' AND id=?",
                                    (receipt_key,)).fetchone():
            receipt = store.get("question_screen", receipt_key)
            if receipt["accepted"]:
                draft = schema.model_validate(store.get("teacher_call", receipt["draft_call"])["result"])
                overlap = gate(store, teacher, draft=draft, evidence=evidence, plan_id=plan_id, run_key=run_key,
                               attempt=attempt, all_plans=all_plans, eval_cases=eval_cases)
                if overlap["status"] == "clear":
                    return draft
                issues = [REPLAN]
            else:
                issues = receipt["issues"]
            prior.append({"opening": receipt["opening"], "issues": issues})
            continue
        data = {
            "role": character.name, "world": character.world, "interlocutor": character.default_interlocutor,
            "canon_cutoff": character.canon_cutoff, "slot": plan_id, "card": card,
            "evidence": evidence,
            "previous_drafts": prior, "attempt": attempt,
        }
        draft, draft_call, _ = teacher.call("question_design",
            "按给定能力卡命制一个自然对话。用户在什么情况下开口、想解决什么、助手应作出什么可观察的回应？"
            "opening 是实际第一条消息，只呈现该用户能提供的信息，不写维度、评分标准、角色卡或答案。"
            "用户可以有新经历，不能预设原作事件、未提供的素材、私交或对方感受。"
            "依据卡片选择任务和难度，避免把所有情境改写成采访、自我介绍或泛泛安慰。"
            "多轮发展依赖前一轮实际回答，给出新信息或约束；后续变式不能只是复述。"
            "只用本分区原文。表达证据只说明表达，事实前提须有事实证据。吸收上次审稿意见重新出题。",
            data, schema)
        issues = opening_errors(draft.opening, [character.name, *character.aliases], previous + protected)
        review_call, review = None, None
        if not issues:
            fact_quotes = {e["id"]: e["quote"] for e in evidence if "fact" in e["uses"]}
            review_schema = QuestionReview if fact_quotes else create_model("VoiceOnlyQuestionReview",
                __base__=QuestionReview, premise_citations=(list[PremiseCitation], Field(max_length=0,
                description="本题没有事实证据，只能返回 []。若题面依赖未给的原作事实，判 supported_premises=false。")))
            review, review_call, _ = teacher.call("independent_question_review",
                "独立审题。假定学生看不到证据、计划和角色卡。检查学生实际收到的开场是否像真实用户、有可识别目的，"
                "与能力卡相符并能在约定轮数内通过实际作答观察；自然单轮寒暄无需强加复杂约束。"
                "只问是否愿意受访、通用的“可以”便能完成，却打算考察角色经历的题，应判能力不可观察。"
                "检查用户看似随口的事实预设、假定的关系或附件。原文缺失不等于角色不知或遗忘；"
                "边界题要有未在场的正面证据，或用户明确留下一个需要澄清的条件。"
                "未来用户将提供的更正可作为多轮设计，但不算已经发生。若正确作答需要猜教师意图或虚构原作，"
                "将相应判据标为 false，指出具体缺口。题目包含原作事实前提或指定 primary_fact_id 时，"
                "在 premise_citations 引用支撑该前提或知识目标的 fact 原文。表达例不能证明事实。"
                "用户自己介绍的物品、经历、当下需求，可以构成题面；如果没有原作事实前提且无知识目标，"
                "requires_canon_premise=false、premise_citations=[]，不要引用表达锚点。"
                "当确实依赖原作事实却只有表达锚时，保留空引用、判 supported_premises=false 并说明缺口。"
                "一般任务可不引用；知识题允许检验学生学到的事实。未知边界题能以恰当澄清作答时，"
                "本来就待澄清的信息并非出题缺口，missing_material 留空。"
                "在 finding 写下可实际使用的判分依据。计算、排序、改写等封闭任务先按题面独立求解，"
                "列出应得结果及格式；不能仅说答案可计算。开放场景描述允许的多种回应与不能接受的错误。",
                {"draft": draft.model_dump(), "card": card, "evidence": evidence,
                 "role": character.name, "interlocutor": character.default_interlocutor}, review_schema)
            failing = [key for key in ("realistic_request", "skill_observable",
                        "answerable_from_visible_context", "supported_premises") if not getattr(review, key)]
            cited = set()
            for citation in review.premise_citations:
                if not citation.quote.strip() or citation.quote not in fact_quotes.get(citation.evidence_id, ""):
                    failing.append("事实前提引用无法在所给事实原文定位。")
                else:
                    cited.add(citation.evidence_id)
            if review.requires_canon_premise and not cited:
                failing.append("题目含原作事实前提，缺少对应的事实依据。")
            if card.get("primary_fact_id") and card["primary_fact_id"] not in cited:
                failing.append("题目未引用知识目标对应的事实原文。")
            if failing or review.missing_material.strip():
                issues = [*failing, review.finding]
                if review.missing_material.strip():
                    issues.append("缺少资料：" + review.missing_material.strip())
        if not issues:
            overlap = gate(store, teacher, draft=draft, evidence=evidence, plan_id=plan_id, run_key=run_key,
                           attempt=attempt, all_plans=all_plans, eval_cases=eval_cases)
            if overlap["status"] != "clear":
                issues = [REPLAN]
        receipt = {
            "slot": plan_id, "run_fingerprint": run_key, "attempt": attempt + 1, "card": card,
            "opening": draft.opening, "accepted": not issues, "issues": issues,
            "draft_call": draft_call, "review_call": review_call,
            "review": review.model_dump() if review else None,
        }
        store.put("question_screen", receipt_key, receipt)
        if not issues:
            return draft
        prior.append({"opening": draft.opening, "issues": issues})
    if REPLAN in issues:
        raise QuestionAttemptsExhausted(f"题目 {plan_id} 三次审题均未通过。现有问法与已有任务重复。请补充同一事件的独立原文或前后文，"
                         "例如角色当时的选择、条件和结果，以便考察新的作答任务；复用旧数据时可另建修订任务。")
    raise QuestionAttemptsExhausted(f"题目 {plan_id} 三次审题均未通过。{'；'.join(issues)}")


class CurriculumTeacher(Teacher):
    def __init__(self, store, backend, card, evidence):
        super().__init__(store, backend)
        self.card = card
        self.evidence = {e["id"]: e for e in evidence}
        self.strict_turn_review = True
        self.scoring_key = None

    def bind_screening(self, plan, all_plans, eval_cases):
        for attempt in range(3):
            receipt = self.store.get("question_screen", digest([plan.run_fingerprint, plan.id, attempt]))
            if receipt["accepted"] and receipt["opening"] == plan.opening:
                overlap = gate(self.store, self, draft=plan, evidence=self.evidence.values(), plan_id=plan.id,
                               run_key=plan.run_fingerprint, attempt=attempt, all_plans=all_plans, eval_cases=eval_cases)
                if overlap["status"] != "clear":
                    raise ValueError(f"{plan.id} 的历史试样未通过语义隔离审核。请从资料确认后重新出题。")
                self.scoring_key = receipt["review"]["finding"]
                return
        raise ValueError("缺少已接受的独立审题回执。")

    def call(self, purpose, instruction, data, schema):
        if "evidence" in data:
            data = {**data, "evidence": [self.evidence[e["id"]] for e in data["evidence"]]}
        anchors = live_anchors(data.get("evidence", ()))
        if purpose == "character_turn" and anchors:
            instruction += LIVE_GENERATION
        if purpose == "character_turn" and self.card["competency"] == "grounded_knowledge":
            instruction += ("这是有原文支持的知识示范。在当前用户确实问到主事实的回合直接作答，"
                            "把实际事实断言的原话及 primary_fact_id 记入 public_claims；其他回合不要重复插入。")
            data = {**data, "primary_fact_id": self.card["primary_fact_id"]}
        if purpose == "user_turn":
            return super().call(purpose, instruction + "依照题目能力卡推进用户目标，不报出评分标准或对方身份。",
                {**data, "question_design": self.card}, schema)
        if purpose != "independent_review":
            return super().call(purpose, instruction, data, schema)
        criteria = self.card["success_criteria"]
        live_fields = {"live_findings": (list[LiveFinding], ...)} if anchors else {}
        extended = create_model("CurriculumTurnVerdicts", __base__=schema, **live_fields, criterion_findings=(
            list[CriterionFinding], Field(min_length=len(criteria), max_length=len(criteria))))
        review_instruction = instruction + (
            "另外逐项核验 numbered_criteria 的判据，criterion_findings 中每个 criterion_index 恰好出现一次。"
            "同一判据涉及多条消息时，引用最直接的一处，在理由里说明其余消息的序号与作用。"
            "criterion_index 是判据序号，message_index 是实际对话消息的序号。"
            "验证用户给出的变化可以引用用户消息，验证助手表现必须引用助手实际回复。"
            "未发生的更正、泛化套话、用户替助手说出的答案、缺乏事实依据的具体回答均不能算已展示。"
            "按用户当时可见的信息评价，不根据拟定情节或生成器声明推断能力。"
            "independent_scoring_key 是审题人事先写下的判分依据；核对题面与实际回复，尤其独立复算封闭任务。")
        if anchors:
            review_instruction += LIVE_REVIEW
        expected = list(range(len(criteria)))
        review_input = {**data, "question_design": self.card, "independent_scoring_key": self.scoring_key,
                        "numbered_criteria": [{"criterion_index": i, "criterion": text}
                                              for i, text in enumerate(criteria)]}
        verdict, call_id, prompt_sha = super().call(purpose, review_instruction, review_input, extended)
        if sorted(f.criterion_index for f in verdict.criterion_findings) != expected:
            # One formatting retry for the same transcript. Both teacher receipts remain in the ledger.
            verdict, call_id, prompt_sha = super().call(
                purpose, review_instruction + "请核对完整判据清单并补齐：每个序号恰有一条结果。",
                {**review_input, "invalid_criterion_indices": [f.criterion_index for f in verdict.criterion_findings]},
                extended)
        findings = verdict.criterion_findings
        messages = data["messages"]
        cited_assistant = False
        errors = live_errors(messages, data["supervised_assistant_indices"], verdict.live_findings, anchors) if anchors else []
        if sorted(f.criterion_index for f in findings) != expected:
            errors.append("评分遗漏或重复了题卡判据。")
        for finding in findings:
            if (finding.message_index >= len(messages) or not finding.quote.strip()
                    or finding.quote not in messages[finding.message_index]["content"]):
                errors.append(f"判据 {finding.criterion_index} 的引用与实际消息不符。")
            elif messages[finding.message_index]["role"] == "assistant":
                cited_assistant = True
            if not finding.demonstrated:
                errors.append(f"判据 {finding.criterion_index} 未展示：{finding.reason}")
        if not cited_assistant:
            errors.append("能力判断没有引用任何实际助手回复。")
        # Failure of a whole-dialogue objective invalidates this training example.
        if errors:
            for index in data["supervised_assistant_indices"]:
                verdict.turns[index].customization = False
                verdict.turns[index].reasons.extend(errors)
        return verdict, call_id, prompt_sha


def write_question_audit(root, *, pilot, wanted, run_key):
    with Store(root / "corpus", read_only=True) as store:
        plans = {p["id"]: p for p in store.objects("plan")}
        accepted = {r["plan"]["id"]: r for r in store.objects("accepted")}
        outcomes = {}
        for outcome in store.objects("attempt_outcome"):
            outcomes.setdefault((outcome["plan_id"], outcome["run_fingerprint"]), []).append(outcome)
        receipts = {}
        for r in store.objects("question_screen"):
            receipts.setdefault((r["slot"], r["run_fingerprint"]), []).append(r)
        overlaps = {(r["slot"], r["run_fingerprint"], r["attempt"]): r for r in store.objects("question_overlap")}
        slots = []
        for split, i in wanted:
            key = f"unified:{split}:{i:05d}"
            active_run = plans.get(key, {}).get("run_fingerprint", run_key)
            screenings = sorted(receipts.get((key, active_run), []), key=lambda r: r["attempt"])
            if not screenings:
                continue
            for screen in screenings:
                guard = overlaps.get((key, active_run, screen["attempt"]))
                if guard:
                    screen["semantic_overlap"] = {k: v for k, v in guard.items() if k not in {"slot", "run_fingerprint", "attempt"}}
                    if guard["status"] != "clear":
                        screen.update(accepted=False, issues=[REPLAN])
            latest = screenings[-1]
            output = {
                "slot": key, "split": split, **latest["card"], "opening": latest["opening"],
                "screenings": [{k: v for k, v in r.items() if k not in {"card", "slot", "run_fingerprint"}}
                               for r in screenings],
                "result": "question_rejected" if not latest["accepted"] else "awaiting_dialogue",
            }
            attempts = sorted(outcomes.get((key, active_run), []), key=lambda r: r["attempt"])
            failures = [r for r in attempts if r["status"] == "rejected"]
            output["dialogue_rejections"] = [{"attempt": r["attempt"] + 1, "reasons": r["reasons"]} for r in failures]
            if len(failures) == 3:
                output["result"] = "dialogue_rejected"
            if key in accepted and latest["accepted"]:
                record = accepted[key]
                provenance = store.get("review_provenance", record["id"])
                review_call = provenance["call_id"]
                review = store.get("teacher_call", review_call)
                output.update(result="accepted", review_call=review_call,
                    criterion_findings=review["result"]["criterion_findings"], record_id=record["id"])
                if "live_findings" in review["result"]:
                    output["live_findings"] = review["result"]["live_findings"]
            slots.append(output)
    counts = Counter(s["competency"] for s in slots if s["result"] == "accepted")
    write_json(root / ("pilot-question-audit.json" if pilot else "dataset-question-audit.json"), {
        "semantic_overlap_protocol": PROTOCOL,
        "target": len(wanted), "accepted": sum(counts.values()), "accepted_by_competency": dict(counts),
        "screen_rejections": sum(not r["accepted"] for s in slots for r in s["screenings"]), "slots": slots,
    })
