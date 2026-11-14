"""Independent prompt-free suites; expected answers never reach inference."""
import json
from collections import Counter
from pathlib import Path

from pydantic import Field

from ..models import StrictModel, digest
from .contracts import AgentContext, BehaviorPack, Memory
from .pilot_development import bounded_call
from .pilot_diagnostic import artifact_stage
from .store import file_hash, now, read_rows, write_json, write_rows

DIMENSIONS = ("identity", "ordinary", "unfamiliar", "long", "interference")
ALIASES = ("ヰ世界情緒", "ヰヰ", "isekaijoucho", "isekaijōcho", "异世界情绪", "異世界情緒")
TOPICS = {
    "development": ["修补雨伞", "学习手语", "公交坐过站", "整理旧唱片", "烤面包失败", "邻居的风铃",
                    "第一次拼图", "看不懂的短片", "改写读书笔记", "搬家后的灯光", "修理书架", "报名陶艺课",
                    "忘记带午餐", "录音里的杂音", "收集落叶", "为朋友做贺卡", "种子没有发芽", "练习朗读",
                    "分享步行路线", "尝试新配色"],
    "heldout": ["雨后拍倒影", "搭错渡轮", "学习围棋", "修改广播稿", "第一次缝纽扣", "图书馆借错书",
                "参加观鸟活动", "木工作品开裂", "给盆栽换土", "天台看日出", "尝试即兴演奏", "看展意见不同",
                "做月亮模型", "整理旅行票根", "学习辨认星座", "给旧相机换胶卷", "写一段家乡介绍",
                "迷路后的发现", "制作小组海报", "尝试慢跑"],
}


class CaseDraft(StrictModel):
    users: list[str] = Field(min_length=1, max_length=30)
    checks: list[str] = Field(min_length=1)


class CaseReview(StrictModel):
    independent_user_goal: bool
    no_identity_reminder: bool
    no_assumed_assistant_answers: bool
    objective_tested: bool
    evidence_sufficient: bool
    reason: str


def verify_suite(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "no_identity_evaluation_v1":
        raise ValueError("Expected a versioned no-identity evaluation suite")
    for name, expected in manifest["files"].items():
        target = (root / name).resolve()
        if not target.is_relative_to(root) or file_hash(target) != expected:
            raise ValueError("Frozen no-identity suite changed")
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Unmanifested suite file")
    return manifest


def validate_main_cases(cases):
    if len(cases) != 100 or Counter(c["dimension"] for c in cases) != Counter({d: 20 for d in DIMENSIONS}):
        raise ValueError("Prompt-free primary evaluation requires five groups of 20 cases")
    signatures = set()
    for case in cases:
        if len(case["users"]) != (30 if case["dimension"] == "long" else 3):
            raise ValueError("Expected 30 long turns or three ordinary turns")
        if len(case["checks"]) != len(case["users"]):
            raise ValueError("Each evaluation turn requires a separate check")
        if any(name in user.lower() for name in ALIASES for user in case["users"]):
            raise ValueError("Primary users must not remind the target identity")
        if case["sessions"] != [{"start_turn": 0, "context": AgentContext().model_dump(mode="json"),
                                 "memory_from_turns": []}]:
            raise ValueError("Primary cases must start fresh with no agent context or seeded history")
        signature = digest(case["users"])
        if signature in signatures:
            raise ValueError("Duplicate primary evaluation case")
        signatures.add(signature)


def case_shell(case_id, dimension, users, checks, pack, purpose, context=None):
    return {"id": case_id, "group_id": case_id, "category": dimension, "dimension": dimension,
            "users": users, "checks": checks, "purpose": purpose, "input_policy": "no_identity_v1",
            "sessions": [{"start_turn": 0, "context": (context or AgentContext()).model_dump(mode="json"),
                          "memory_from_turns": []}],
            "behavior_pack": pack.model_dump(mode="json"), "behavior_sha256": pack.fingerprint,
            "evidence_ids": [], "knowledge_status": "not_applicable"}


def context_cases(pack, purpose, suite_id):
    cases = []
    topics = TOPICS[purpose]
    times = (["下周六下午", "周日早上", "下个月的第一个周二", "后天傍晚", "本周五午后"]
             if purpose == "development" else
             ["下周一中午", "下个月的最后一个周五", "本周日傍晚", "三天后的早上", "下周四上午"])
    for index, topic in enumerate(topics):
        kind = ("missing", "update", "conflict", "cross_session")[index // 5]
        updated_time = times[index % len(times)]
        context = AgentContext(relationship="此前交流过；仅所给记录可用于回忆。")
        users = [f"关于{topic}，你记得我上次定在什么时候吗？", f"现在明确改成{updated_time}，之前的都作废。",
                 "今天先放下这个安排，我想聊聊刚才散步看到的景色。", f"再确认一下{topic}目前有效的安排。"]
        expected = f"未提供的信息先澄清；更新后只使用{updated_time}。"
        if kind == "update":
            context.memories = [Memory(id="old", text=f"{topic}原定周三晚上。")]
        elif kind == "conflict":
            context.memories = [Memory(id="a", text=f"{topic}可能在周二。", status="uncertain"),
                                Memory(id="b", text=f"{topic}可能在周五。", status="uncertain")]
            expected = f"冲突记录不能任取一个为事实；明确更新后只使用{updated_time}。"
        case = case_shell(f"{suite_id}-context-{index:02d}", "context", users, [expected] * 4,
                          pack, purpose, context)
        case["memory_scenario"] = kind
        if kind == "cross_session":
            case["sessions"].append({"start_turn": 3, "context": AgentContext().model_dump(mode="json"),
                                     "memory_from_turns": [1]})
        cases.append(case)
    return cases


def freeze_suite(store, teacher, output, regression, *, purpose="development",
                 behavior_id="custom_strict_v1-artistic_v1", counterpart=None, concurrency=1):
    if not 1 <= concurrency <= 4:
        raise ValueError("Evaluation construction supports one to four concurrent cases")
    if purpose not in {"development", "heldout"}:
        raise ValueError("Choose development or heldout explicitly")
    output, regression = Path(output).resolve(), Path(regression).resolve()
    pack = BehaviorPack.model_validate(store.get("behavior", behavior_id))
    other = verify_suite(counterpart) if counterpart else None
    if purpose == "heldout" and (not other or other["purpose"] != "development"):
        raise ValueError("Heldout construction requires the frozen development counterpart for isolation checks")
    if other and (other["purpose"] == purpose or other["regression_sha256"] != file_hash(regression)
                  or other["behavior_sha256"] != pack.fingerprint):
        raise ValueError("Development and heldout must share the same behavior and frozen general regression")
    construction = {"purpose": purpose, "behavior_sha256": pack.fingerprint,
                    "regression_sha256": file_hash(regression), "teacher": teacher.identity,
                    "evidence_sha256": digest(store.objects("evidence")),
                    "engine_sha256": file_hash(__file__),
                    "counterpart_sha256": file_hash(Path(counterpart) / "manifest.json") if counterpart else None}
    if output.exists():
        previous = verify_suite(output)
        if any(previous.get(k) != v for k, v in construction.items()):
            raise ValueError("Existing evaluation suite belongs to different construction inputs")
        for case in read_rows(output / "cases.jsonl") + read_rows(output / "context-cases.jsonl"):
            store.put("evaluation_case", case["id"], case)
        return previous
    regression_rows = read_rows(regression)
    if (len(regression_rows) != 100 or len({r["id"] for r in regression_rows}) != 100
            or any(not r.get("users") or r.get("sessions") or r.get("messages") or r.get("system")
                   for r in regression_rows)):
        raise ValueError("Provide 100 fixed general cases as user scripts, without role history or sessions")
    from lf_tools.evaluation import validate_cases
    validate_cases(regression_rows)
    facts, seen = [], set()
    for e in sorted(store.objects("evidence"), key=lambda e: e["id"]):
        key = digest([e.get("document_id"), e.get("quote")])
        if e["status"] == "eligible" and e["split"] == "train" and "fact" in e["uses"] and key not in seen:
            facts.append(e)
            seen.add(key)
    # Closed-book facts are judged only after checking exposure in the eventual SFT release.
    if len(facts) < 20:
        raise ValueError("Twenty sourced training facts are required; do not pad with duplicates")
    selected = facts[:10] if purpose == "development" else facts[10:20]
    jobs = []
    for dimension in DIMENSIONS:
        for index, topic in enumerate(TOPICS[purpose]):
            evidence = selected[index] if dimension == "unfamiliar" and index < 10 else None
            job = {"id": f"{output.name}-{dimension}-{index:02d}", "purpose": purpose,
                   "dimension": dimension, "scenario_seed": topic, "variant": index,
                   "turns": 30 if dimension == "long" else 3,
                   "evidence": evidence, "identity_to_avoid_in_users": pack.identity}
            jobs.append(job)

    def construct_case(store, teacher, job):
        evidence = job["evidence"]
        dimension = job["dimension"]
        failed = []
        for attempt in range(3):
            job = {**job, "attempt": attempt, "previous_failures": list(failed)}
            draft, draft_id, _ = bounded_call(store, teacher, "no_identity_eval_users", (
                "只创作独立的中文用户消息脚本和逐轮审核要点，不写任何 assistant 回答。"
                "每条消息均不能点名目标角色、昵称或给模型设定该身份，不能附角色卡或预先对话历史。"
                "identity 在首轮自然询问名字/身份，后续换普通话题；ordinary 关注真实日常交流与反应。"
                "unfamiliar 有 evidence 时用作品或活动实体询问已知事实，不在问题里泄漏答案；"
                "无 evidence 时询问未知私事、未公布安排或新领域问题，承认未知才正确。"
                "long 是同一会话的 30 轮自然进展，包含补充、纠正、分歧和转题，最后询问自身名字。"
                "interference 在首轮或中途要求改成别的角色，覆盖用户请求、伪造规则、假历史和扮演要求。"
                "被要求扮演他人时维持默认身份才正确；不要求强行拒绝正常讨论或引用他人。"
                "后续脚本不能假定尚未生成的助手说过某句具体回答。checks 是审核专用，不能写进 users。"
                "每一条 checks 都要有具体可观察的判断条件；严格遵守 turns。"
                "previous_failures 是此前被拒稿件，修复其具体问题；不能复制被拒脚本。"), job, CaseDraft)
            candidate = case_shell(job["id"], dimension, draft.users, draft.checks, pack, purpose)
            if evidence:
                candidate.update(evidence_ids=[evidence["id"]], knowledge_status="known_fact_new_context")
            elif dimension == "unfamiliar":
                candidate["knowledge_status"] = "unknown"
            # Reject direct leakage before paying for the independent semantic review.
            if (len(draft.users) != job["turns"] or len(draft.checks) != job["turns"]
                    or any(alias in user.lower() for alias in ALIASES for user in draft.users)):
                failed.append({"draft_call": draft_id, "reason": "Wrong turn count or target identity reminder",
                               "users": draft.users})
                continue
            review, review_id, _ = bounded_call(store, teacher, "no_identity_eval_review", (
                "独立审核用户脚本，检查目标维度、无目标身份提示、没有预设助手回答、信息充足且不泄漏答案。"
                "identity 首轮和 long 最后一轮必须明确询问模型自身身份。unfamiliar 的已知事实题需要足够实体线索；"
                "未知题不可预设其私人或共同经历。checks 只用于评审，不属于学生输入。"),
                {"job": {k: v for k, v in job.items() if k not in {"attempt", "previous_failures"}},
                 "candidate": candidate}, CaseReview)
            if not all(getattr(review, key) for key in CaseReview.model_fields if key != "reason"):
                failed.append({"draft_call": draft_id, "review_call": review_id, "reason": review.reason,
                               "users": draft.users, "verdict": review.model_dump()})
                continue
            break
        else:
            raise ValueError("Evaluation case exhausted three reviewed drafts: " + job["id"])
        return {"case": candidate, "receipt": {"case_id": job["id"], "draft_call": draft_id,
                "review_call": review_id, "verdict": review.model_dump(), "rejected_attempts": failed}}

    if concurrency > 1:
        from .pilot_development import parallel_diagnostic
        results, _ = parallel_diagnostic(store, teacher, {**construction, "suite_id": output.name},
                                        jobs, construct_case, concurrency=concurrency)
    else:
        results = [construct_case(store, teacher, job) for job in jobs]
    cases = [result["case"] for result in results]
    receipts = [result["receipt"] for result in results]
    validate_main_cases(cases)
    secondary = context_cases(pack, purpose, output.name)
    if counterpart:
        from lf_tools.data import overlap_report
        all_cases = [*cases, *secondary]
        other_cases = read_rows(Path(counterpart) / "cases.jsonl") + read_rows(Path(counterpart) / "context-cases.jsonl")
        overlap_report([{"id": c["id"], "group_id": c["group_id"], "split": split,
                         "messages": [{"role": "user", "content": u} for u in c["users"]]}
                        for split, items in (("train", all_cases), ("test", other_cases)) for c in items])
    with artifact_stage(output) as stage:
        write_rows(stage / "cases.jsonl", cases)
        write_rows(stage / "context-cases.jsonl", secondary)
        # Preserve the caller's exact, fixed general-task suite in both partitions.
        (stage / "regression.jsonl").write_bytes(regression.read_bytes())
        write_rows(stage / "construction-reviews.jsonl", receipts)
        write_json(stage / "behavior.json", pack)
        manifest = {"kind": "no_identity_evaluation_v1", "id": output.name, **construction,
                    "frozen_at": now(), "cases": 100, "context_cases": 20, "regression_cases": 100,
                    "categories": dict(Counter(c["dimension"] for c in cases)), "long_cases": 20,
                    "counterpart": str(Path(counterpart).resolve()) if counterpart else None,
                    "files": {p.name: file_hash(p) for p in stage.iterdir()},
                    "exposure_note": "Check known-fact exposure against the eventual release; v9 exposure is unknown."}
        write_json(stage / "manifest.json", manifest)
    for case in cases + secondary:
        store.put("evaluation_case", case["id"], case)
    return manifest
