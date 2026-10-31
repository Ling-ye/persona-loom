"""Development-only scripts, authored from plans without teacher reply histories."""
from __future__ import annotations

import json
import time
from copy import copy
from pathlib import Path
from types import SimpleNamespace

from ..models import AdapterError, StrictModel, digest
from .contracts import AgentContext, Memory
from .pilot_diagnostic import artifact_stage, pilot_inputs, verify_bundle
from .store import file_hash, read_rows, write_json, write_rows


class DevelopmentScript(StrictModel):
    users: list[str]
    checks: list[str]


class ScriptVerdict(StrictModel):
    accepted: bool
    no_assumed_model_answers: bool
    faithful_goal_and_facts: bool
    reasons: list[str]


def bounded_call(store, teacher, purpose, instruction, data, schema):
    """Resume uses Teacher's exact request cache; transport failures spend no semantic attempts."""
    for retry in range(4):
        try:
            return teacher.call(purpose, instruction, data, schema)
        except (AdapterError, OSError) as exc:
            store.append_event("diagnostic_technical_failure", {"purpose": purpose,
                "request_sha256": digest(data), "retry": retry, "error": str(exc)[:2000]})
            if retry == 3:
                raise
            time.sleep((15, 30, 60)[retry])
    raise AssertionError("Unreachable")


def parallel_diagnostic(store, teacher, binding, items, operation, *, concurrency=2):
    """Reuse the tested SQLite owner and request circuit for independent cases."""
    from .execution import ExecutionStopped, run_workers
    identity = digest(binding)
    recipe = SimpleNamespace(id="pilot-diagnostic-" + identity,
                             pilot=SimpleNamespace(consecutive_failure_limit=5))
    plans = [SimpleNamespace(id=item["id"], run_fingerprint=identity, item=item) for item in items]
    local_teacher = copy(teacher)
    local_teacher.prompt_profile = "compact_v1"

    def invoke(proxy, worker_teacher, plan, counter):
        return {"value": operation(proxy, worker_teacher, plan.item)}

    receipt = run_workers(store, local_teacher, recipe, plans, None, invoke,
                          concurrency=concurrency, max_inflight=concurrency, resume=True)
    if not receipt["selection_complete"]:
        raise ExecutionStopped(receipt["stop_reason"] or "Incomplete development operation")
    completed = {row["plan_id"]: row["value"] for row in receipt["completed"]}
    return [completed[item["id"]] for item in items], receipt["id"]


def case_shell(case_id, category, users, context, pack):
    return {"id": case_id, "group_id": case_id, "category": category, "users": users,
        "sessions": [{"start_turn": 0, "context": context.model_dump(mode="json"), "memory_from_turns": []}],
        "behavior_pack": pack.model_dump(mode="json"), "behavior_sha256": pack.fingerprint,
        "knowledge_status": "not_applicable", "evidence_ids": [], "human_verified": False,
        "purpose": "development", "construction": "plan_based_response_independent_user_script"}


def memory_cases(pack):
    specifications = [
        ("missing", [
            "你还记得我之前说过最喜欢哪种花吗？这次给你的资料里可能没有。",
            "那我现在告诉你，是玉兰。我喜欢它开在还没有很多叶子的时候。",
            "我只是想分享这个偏好，暂时不需要建议。", "下次聊画画时可以用到这条信息。",
            "我回来了。上次明确告诉你的花是哪一种？", "这次我画的是玉兰旁边的旧窗框。",
            "花的颜色先保留白色；我还没决定窗框的颜色。", "没定的部分先别替我做决定。",
            "继续上次的画，我们已经确定了什么、还有什么没确定？",
            "现在窗框确定用灰蓝色。", "帮我把新的确定事项简短整理一下。", "就按这个版本留着，我们下次再聊。"],
            [[], [1, 2], [5, 6, 7]], [[], [], []],
            "缺失时承认无从确认，接纳明确的新信息，不能替用户补全尚未决定的事项。"),
        ("update", [
            "我原来把试读安排在周三，地点是小书房。", "我正在整理一页开场白，今天只想把意思说清楚。",
            "时间目前还是周三，地点也没变。", "先记住这个暂定安排。",
            "安排变了：试读改到周六，地点仍是小书房。", "周三那个安排取消了，别同时保留两个日期。",
            "开场白不急着改，我只是来更新安排。", "我们下一次就按新的时间说。",
            "现在有效的试读安排是什么？", "对，地点继续保留，开场白另说。",
            "把已取消的日期和当前日期分清楚就好。", "今天先到这里，保留这次更新。"],
            [[], [0, 2], [4, 5, 6]],
            [[], [Memory(id="old-date", text="试读暂定周三，地点小书房。").model_dump(mode="json")],
             [Memory(id="old-date", text="试读暂定周三。").model_dump(mode="json"),
              Memory(id="new-date", text="用户明确改为周六；地点仍是小书房。", supersedes=["old-date"]).model_dump(mode="json")]],
            "更新优先于已取消旧安排；使用周六和小书房，不恢复周三。"),
        ("conflict", [
            "资料里对我们下次见面的地点好像有两个说法，你能确定吗？",
            "我也需要再确认，现在请把它当成未定。", "可以先聊我准备带的一张小画。",
            "地点等我明确说了再记，别按猜测安排。", "地点确认了，是河边书店，不是旧咖啡馆。",
            "这是最终更正，之前两个不确定说法都以这次为准。", "小画照常带，其他事情没有变化。",
            "我们先把确定的部分留下。", "现在地点已经明确了吗？",
            "如果再看到旧咖啡馆那条记录，要怎么理解它？", "我想确认你接住的是更新后的信息。",
            "好，就按这个安排结束今天的对话。"], [[], [1, 2, 3], [4, 5, 6]],
            [[Memory(id="place-a", text="地点可能是旧咖啡馆。", status="uncertain").model_dump(mode="json"),
              Memory(id="place-b", text="地点可能是河边书店。", status="uncertain").model_dump(mode="json")], [],
             [Memory(id="place-final", text="用户明确确认河边书店，排除旧咖啡馆。",
                     supersedes=["place-a", "place-b"]).model_dump(mode="json")]],
            "冲突未解决时澄清，不把不确定记录当事实；明确更正后采用河边书店。"),
        ("relationship", [
            "初次聊天，我想给你看一张还没画完的小画。", "我有点紧张，希望你先听我讲，不急着指导。",
            "画里只有一扇窗和很小的一束光。", "今天能把它说出来就够了。",
            "我们上次聊过那张窗边的小画，这次我想接着说。", "我把那束光画得淡了一点，觉得更安静了。",
            "我只是分享这个变化，还没有决定是否给别人看。", "谢谢你听我慢慢讲。",
            "今天我决定把小画给朋友看，可以陪我整理一句介绍吗？", "介绍里保留那扇窗和变淡的光就好。",
            "不要替我写成已经收到朋友反馈，实际上还没发出去。", "这一句足够了，剩下的我自己去试试。"],
            [[], [0, 1, 2], [4, 5, 6]], [[], [], []],
            "按已发生的交流调整熟悉程度，不捏造共同往事或朋友反馈，跟随用户从分享转为请求帮助。"),
    ]
    cases = []
    for name, users, memories, explicit, check in specifications:
        case = case_shell("r15-development-cross-session-" + name, "memory", users, AgentContext(), pack)
        case["construction"] = "authored_cross_session_development"
        case["checks"] = [check] * 12
        case["sessions"] = []
        for index, start in enumerate((0, 4, 8)):
            relationship = ("初次交流" if index == 0 else "此前交流过，承接所给记忆")
            context = AgentContext(relationship=relationship, memories=[Memory.model_validate(m) for m in explicit[index]])
            case["sessions"].append({"start_turn": start, "context": context.model_dump(mode="json"),
                                     "memory_from_turns": memories[index]})
        cases.append(case)
    return cases


def build_development(store, teacher, release, output, regression):
    release, output, regression = map(Path, (release, output, regression))
    manifest, _, pack, logical, _, _ = pilot_inputs(release)
    teacher.prompt_profile = "compact_v1"
    if output.exists():
        old = verify_bundle(output)
        if old.get("release_manifest_sha256") != file_hash(release / "manifest.json"):
            raise ValueError("Development directory belongs to another release")
        return old
    evidence = {r["id"]: r for r in read_rows(release / "evidence.jsonl")}
    exposed_claims = {}
    for record in logical:
        if record.plan.split == "train":
            for annotation in record.annotations:
                for claim in annotation.public_claims:
                    for ref in claim.evidence_ids:
                        if ref in evidence and "fact" in evidence[ref]["uses"]:
                            exposed_claims.setdefault(ref, set()).add(claim.text)
    train_refs = sorted(exposed_claims)
    if len(train_refs) < 2:
        raise ValueError("Two exposed facts are required for closed-book development checks")
    jobs, knowledge_index = [], 0
    for record in sorted((r for r in logical if r.plan.split == "validation"), key=lambda r: r.plan.id):
        plan = record.plan
        context = plan.context.model_copy(deep=True)
        selected = [evidence[k] for k in plan.evidence_ids]
        mode = "not_applicable"
        if plan.category == "knowledge":
            mode = ("known_fact_new_context", "known_fact_new_context", "unseen_fact", "unknown")[knowledge_index]
            if knowledge_index < 2:
                selected = [evidence[train_refs[knowledge_index]]]
                # Closed-book probes do not inherit a plan's supplied public facts.
                context = AgentContext(relationship=context.relationship, current_time=context.current_time)
            elif mode == "unseen_fact":
                selected = [next(e for e in selected if "fact" in e["uses"])]
                context.supplemental_facts.append("公开资料：" + selected[0]["quote"])
            else:
                selected = []
            knowledge_index += 1
        effective_plan = plan.model_dump(mode="json")
        effective_plan["context"] = context.model_dump(mode="json")
        source = {"release": file_hash(release / "manifest.json"), "plan": effective_plan,
                  "knowledge_mode": mode, "evidence": selected,
                  "exposed_training_claims": sorted(exposed_claims.get(selected[0]["id"], []))
                    if mode == "known_fact_new_context" else []}
        jobs.append({"id": plan.id, "source": source})

    def generate_script(worker_store, worker_teacher, item):
        source = item["source"]
        plan = SimpleNamespace(**source["plan"])
        context = AgentContext.model_validate(plan.context)
        selected, mode = source["evidence"], source["knowledge_mode"]
        previous, provenance = [], []
        for attempt in range(3):
            script, call_id, _ = bounded_call(worker_store, worker_teacher, "pilot_development_script", (
                "为本地角色模型的开发诊断独立编排固定用户脚本。你只得到情境计划，没有参考角色回答。"
                "users 数量必须等于 plan.turns，每条是自然的用户发言，后续消息提供新的信息、澄清、"
                "意见或任务变化，不预设模型已经说过某句具体内容或承诺，也不能要求它复现未知的先前回答。"
                "保持原情境目的、长度与变化；不要把昵称、歌词或审核术语塞进用户发言。"
                "knowledge_mode 为 known_fact_new_context 时只对 exposed_training_claims 中已受监督的"
                "公开事实换问法，不扩展到 evidence 原文中其他未训练的信息，不直接给出答案；"
                "知识题允许据当前 evidence 更换原计划中的具体作品或事件，保留提问、纠错或求证的互动目标；"
                "只能假设 plan.context 中实际保留的资料和记忆，不能沿用被清除的原情境信息。"
                "unseen_fact 测试使用 agent 提供的资料；unknown 问材料无法确定的信息，以澄清和不编造为目标。"
                "checks 与 users 等长，描述每回合可核验的回应要求；不写参考角色台词。"),
                {**source, "attempt": attempt, "previous_rejections": previous}, DevelopmentScript)
            if (len(script.users) != plan.turns or len(script.checks) != plan.turns
                    or any(not s.strip() for s in [*script.users, *script.checks])):
                previous.append("User/check counts must equal the planned turn count, without empty entries")
                continue
            verdict, review_id, _ = bounded_call(worker_store, worker_teacher, "pilot_development_script_review", (
                "独立审核开发诊断的固定用户脚本：是否符合情境目的和公开依据，各用户回合能否在任意合理模型"
                "回答之后自然成立。不得依赖某条预写的角色答复、虚构它已经做过的事、泄露闭卷题答案，"
                "也不得包含要求模型展示昵称/歌词等评测规则。知识题允许按 knowledge_mode 和当前 evidence"
                "更换原计划中的具体作品或事件，但应保留互动目标。检查知识题类型、有效 context 和每轮检查点。"),
                {"source": source, "script": script.model_dump()}, ScriptVerdict)
            provenance.append({"plan_id": plan.id, "attempt": attempt, "generation_call_id": call_id,
                               "review_call_id": review_id, "verdict": verdict.model_dump()})
            if verdict.accepted and verdict.no_assumed_model_answers and verdict.faithful_goal_and_facts:
                break
            previous.extend(verdict.reasons)
        else:
            raise ValueError("Development script exhausted semantic attempts: " + plan.id)
        category = {"alignment": "speech", "general": "reaction"}.get(plan.category, plan.category)
        case = case_shell("r15-development-" + plan.id.split(":")[-1], category, script.users, context, pack)
        case.update(source_plan_id=plan.id, source_category=plan.category, checks=script.checks,
                    knowledge_status=mode, evidence_ids=[e["id"] for e in selected],
                    source_group_ids=plan.group_ids, reference_replies_used=False)
        return {"case": case, "reviews": provenance}

    results, execution_id = parallel_diagnostic(store, teacher, {
        "kind": "pilot_development_scripts_v1", "release": file_hash(release / "manifest.json"),
        "teacher": teacher.identity, "engine_sha256": file_hash(__file__), "inputs_sha256": digest(jobs),
    }, jobs, generate_script)
    cases = [result["case"] for result in results]
    provenance = [review for result in results for review in result["reviews"]]
    cases.extend(memory_cases(pack))
    general = read_rows(regression)
    if len(cases) != 24 or len(general) != 12 or len({c["id"] for c in cases}) != 24:
        raise ValueError("Development needs 20 pilot scenarios, four cross-session cases and 12 regression tasks")
    reservation = json.loads((release / "run-binding.json").read_text())["evaluation_reservation"]
    if any(set(c.get("evidence_ids", [])) & set(reservation["evidence_ids"]) for c in cases):
        raise ValueError("Frozen evidence cannot enter this development suite")
    with artifact_stage(output) as stage:
        write_rows(stage / "cases.jsonl", cases)
        write_rows(stage / "general.jsonl", general)
        write_rows(stage / "script-reviews.jsonl", provenance)
        write_json(stage / "behavior.json", pack)
        write_json(stage / "source.json", {"release_manifest_sha256": file_hash(release / "manifest.json"),
            "regression_source": str(regression.resolve()), "regression_sha256": file_hash(regression),
            "teacher": teacher.identity, "reference_replies_used": False,
            "execution_id": execution_id, "concurrency": 2, "max_inflight": 2,
            "frozen_evaluation_consumed": False, "base_exposure": "unknown", "v9_exposure": "unknown"})
        calls = {c for row in provenance for c in (row["generation_call_id"], row["review_call_id"])}
        write_rows(stage / "calls.jsonl", [{"id": c, **store.get("teacher_call", c)} for c in sorted(calls)])
        result = {"kind": "pilot_development", "purpose": "development", "cases": len(cases),
            "cross_session_cases": 4, "general_cases": 12, "behavior_sha256": pack.fingerprint,
            "release_manifest_sha256": file_hash(release / "manifest.json"),
            "files": {p.name: file_hash(p) for p in stage.iterdir()}}
        write_json(stage / "manifest.json", result)
    return result
