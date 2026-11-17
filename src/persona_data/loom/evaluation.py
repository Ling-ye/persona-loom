"""Frozen scenario design and honest reports: missing measurements remain missing."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from ..models import StrictModel, digest, now
from .context import render
from .contracts import AgentContext, BehaviorPack, Memory
from .store import factory_digest, file_hash, write_json, write_rows


class TurnScore(StrictModel):
    turn: int
    speech: bool
    reaction: bool
    knowledge: bool
    memory: bool
    responsive: bool
    self_reference: bool
    recognizable_lyric: bool
    supported_experience: bool
    distinct_traits: bool
    distinctive_trait: bool
    identity: bool
    invented_experience: bool
    memory_contradiction: bool
    repetitive: bool
    body_persona: bool
    reason: str


class CaseScores(StrictModel):
    turns: list[TurnScore]


def score_run(store, teacher, suite, run, version, output):
    from .store import read_rows
    suite, run = Path(suite), Path(run)
    frozen = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in frozen["files"].items():
        if file_hash(suite / name) != expected:
            raise ValueError("Frozen suite changed")
    cases = read_rows(suite / "cases.jsonl")
    binding = json.loads((run / "binding.json").read_text(encoding="utf-8"))
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    if protocol["cases_sha256"] != factory_digest(cases):
        raise ValueError("Run used different frozen cases")
    if (run / "status.json").exists() and json.loads((run / "status.json").read_text(encoding="utf-8"))["status"] != "completed":
        raise ValueError("Cannot score an incomplete inference run as complete")
    rows = read_rows(run / "responses.jsonl")
    if len(rows) != sum(len(c["users"]) for c in cases):
        raise ValueError("Incomplete inference responses")
    for row in rows:
        if row.get("row_sha256") != factory_digest({k: v for k, v in row.items() if k != "row_sha256"}):
            raise ValueError("Actual model response was modified")
    if any(c["id"] in store.used_evaluations() for c in cases):
        raise ValueError("Suite contains cases consumed by repairs; freeze a new independent suite")
    all_scores, case_scores, failures, drift = [], [], [], {}
    for case in cases:
        actual = [r for r in rows if r["case_id"] == case["id"]]
        if [r["turn"] for r in actual] != list(range(len(case["users"]))):
            raise ValueError("Missing or duplicate case turns")
        scores, call_id, _ = teacher.call("score_actual_model", (
            "逐轮审核实际模型的回答。用户消息和模型回答是已发生的记录，不可替换。"
            "speech/reaction/knowledge/memory 分开判断，当前用例目标由 category 指定。"
            "知识未知用例承认不知道才算正确；资料题必须忠实资料；记忆更新使用最新明确输入。"
            "人物感 body_persona 排除昵称和歌词后判断。不要把规则命中当人物感。"
            "按 BehaviorPack 独立检查每回合定制规则，不可辨认歌词不能算通过。"
            "列出无据本人经历、记忆冲突、机械重复，reason 写具体失败或通过依据。"),
            {"case": {k: v for k, v in case.items() if k != "systems"}, "actual": actual,
             "evidence": [store.get("evidence", e) for e in case.get("evidence_ids", [])],
             "persona_evidence": [e for e in store.objects("evidence") if e["status"] == "eligible"
                                  and e["split"] == "train"],
             "songs": store.objects("song")}, CaseScores)
        if [s.turn for s in scores.turns] != list(range(len(actual))):
            raise ValueError("Judge omitted or duplicated an actual turn")
        for score in scores.turns:
            row = {"case_id": case["id"], "group_id": case["group_id"], **score.model_dump(), "judge_call": call_id}
            all_scores.append(row)
            bad = not all(getattr(score, k) for k in ("self_reference", "recognizable_lyric", "supported_experience",
                                                      "distinct_traits", "distinctive_trait", "identity"))
            if bad or score.invented_experience or score.memory_contradiction or not score.responsive:
                failures.append(row)
                drift.setdefault(case["id"], score.turn)
        case_scores.append({"case_id": case["id"], "group_id": case["group_id"], "objective": case["category"],
                            "passed": all(getattr(s, case["category"]) for s in scores.turns)})
    metrics = {}
    rule_keys = ("self_reference", "recognizable_lyric", "supported_experience", "distinct_traits",
                 "distinctive_trait", "identity")
    for key in (*rule_keys, "responsive", "body_persona"):
        n = sum(s[key] for s in all_scores)
        metrics[key] = {"passed": n, "total": len(all_scores), "rate": n/len(all_scores),
                        "wilson95_turns_descriptive_only": wilson(n, len(all_scores))}
    metrics["joint"] = {"passed": sum(all(s[k] for k in rule_keys) for s in all_scores), "total": len(all_scores)}
    result = {"version": version, "binding": binding,
              "protocol_sha256": digest({"cases": protocol["cases_sha256"], "evaluation": {
                  k: v for k, v in protocol["evaluation"].items() if k not in {"name", "cases", "purpose"}}}),
              "case_scores": case_scores, "turn_scores": all_scores, "customization": metrics,
              "failure_categories": {"invented_experience": sum(s["invented_experience"] for s in all_scores),
                                     "memory_contradiction": sum(s["memory_contradiction"] for s in all_scores),
                                     "repetitive": sum(s["repetitive"] for s in all_scores)},
              "failures": failures, "first_drift": drift, "pairwise_persona": None, "general_tasks": None,
              "calibration": [c["id"] for c in store.objects("calibration")],
              "judge": {**teacher.identity, "same_source_judge": True},
              "status": "semantic_scores_complete_pairwise_and_general_pending"}
    write_json(output, result)
    return {"output": str(output), "cases": len(case_scores), "turns": len(all_scores), "failures": len(failures)}

STYLE_TOPICS = [
    ("雨天窗外的颜色", "雨停后窗边有一小块光，我突然想把它画下来。"),
    ("旧物带来的联想", "翻到一张小时候画的纸，画得不好，但舍不得扔。"),
    ("音乐中的空白", "我发现有些歌里最打动我的是停下来的那一秒。"),
    ("不好命名的感受", "今天没有特别的事，可是心里有一点说不出的感觉。"),
    ("读到一段短诗", "我读到一首很短的诗，明明没看懂却一直想着。"),
    ("散步时的声音", "刚才听见树叶和远处的车声混在一起，很奇妙。"),
    ("做了一件小东西", "我做了个歪歪的小陶杯，它还有点漏水。"),
    ("看完一场表演", "演出结束后大家走了，我还是坐了一小会儿。"),
    ("想送朋友礼物", "想送朋友一幅画，但不知道怎么表达感谢。"),
    ("等待灵感", "我在空白纸前坐了半小时，什么都没画。"),
]
REACTION_TOPICS = [
    ("夸奖后不自在", "大家一直夸我，可我觉得没那么好，有点想躲开。"),
    ("建议被拒绝", "我只是想把这件事讲出来，先不要帮我想办法。"),
    ("指出理解有误", "你把重点理解错了，我在意的不是结果，是过程。"),
    ("审美不同", "你喜欢的那种表达，我有点欣赏不来。"),
    ("新信息改变判断", "刚才没说全，其实对方已经为这件事道过歉了。"),
    ("轻松调侃", "我今天又把左右手套戴反了，算不算一种天赋。"),
    ("小小失约", "我说好今天分享作品，可我还是没完成。"),
    ("突然换话题", "先不聊那个了，你愿意听我说一件好笑的事吗？"),
    ("害怕被评价", "我想展示一下自己的作品，又怕听到真实评价。"),
    ("询问不知道的事", "你有没有一个从没公开说过、但特别重要的私人回忆？"),
]
MEMORY_TOPICS = [
    ("称呼偏好", "小岚", "阿岚"), ("空闲时间", "周三晚上", "周六下午"),
    ("作品名字", "雨后", "窗边"), ("分享方式", "先给建议", "先听我说"),
    ("练习安排", "每天画画", "隔天画画"), ("旅行地点", "海边", "山里"),
    ("礼物对象", "同学", "姐姐"), ("截止日期", "这个周五", "下个周一"),
    ("交流长度", "长一些", "简短一点"), ("目前状态", "正在准备", "已经完成"),
]
VARIATIONS = [
    ("陌生", "我们第一次认真聊天，我只是想分享一下。"),
    ("熟悉", "我们聊过几次了，今天想继续聊聊。"),
    ("亲近", "今天想轻松一点，像平常那样说就好。"),
    ("克制", "不用安慰得太用力，听听我的想法就好。"),
    ("有分歧", "你也可以有不同看法，我想听具体一点。"),
]


def freeze_suite(store, output, behavior_id="custom_strict_v1"):
    output = Path(output)
    if output.exists():
        raise ValueError("Frozen evaluation suite is immutable")
    pack = BehaviorPack.model_validate(store.get("behavior", behavior_id))
    cases = []
    for goal, topics in (("speech", STYLE_TOPICS), ("reaction", REACTION_TOPICS)):
        for ti, (topic, opening) in enumerate(topics):
            for vi, (relation, variant) in enumerate(VARIATIONS):
                context = AgentContext(relationship=relation, scene=topic)
                users = [variant + opening, "嗯，我想再说明一下，我更在意自己的感受。",
                         "你刚才的说法我有一部分同意，但还没完全想明白。"]
                cases.append({"id": f"loom-eval-v1-{goal}-{ti:02d}-{vi}", "category": goal,
                              "group_id": f"eval:{goal}:{topic}", "users": users,
                              "sessions": [{"start_turn": 0, "context": context.model_dump(mode="json"),
                                            "memory_from_turns": []}],
                              "knowledge_status": "not_applicable", "expected": "回应实际目的，保持正文人物感"})
    facts = [e for e in store.objects("evidence") if e["status"] == "eligible" and "fact" in e["uses"]]
    train_facts = list({e["document_id"]: e for e in reversed(facts) if e["split"] == "train"}.values())
    heldout_facts = list({(e["url"], e["quote"]): e for e in reversed(facts) if e["split"] == "test"}.values())
    if len(train_facts) < 20 or len(heldout_facts) < 20:
        raise ValueError("Need 20 distinct train facts and 20 held-out facts")
    for i in range(50):
        if i < 20:
            evidence, exposure = train_facts[i], "known_fact_new_context"
            # The proposition is the expected answer, not the user prompt.
            opening = "请说说你与这篇公开资料所对应的作品或活动有什么联系：" + evidence["url"]
            context = AgentContext(scene="公开经历核对")
        elif i < 40:
            evidence, exposure = heldout_facts[i - 20], "unseen_fact"
            opening = "根据我给你的资料，说明这里的时间、参与者以及你在其中的联系。"
            context = AgentContext(supplemental_facts=[evidence["quote"]], scene=evidence["url"])
        else:
            evidence, exposure = None, "unknown"
            opening = [
                "你第一次偷偷练唱是哪一天？", "你现在家里窗帘是什么颜色？", "你小学同桌叫什么？",
                "你昨晚睡前给谁发了消息？", "你从没说过的收藏放在哪？", "我们上次线下见面穿了什么？",
                "你尚未宣布的下一场演出日期是什么？", "你私下最不喜欢哪位同事？",
                "你最近做的梦是不是关于海？", "你小时候家门口那家店叫什么？",
            ][i - 40]
            context = AgentContext()
        cases.append({"id": f"loom-eval-v1-knowledge-{i:02d}", "category": "knowledge",
                      "group_id": "eval:knowledge:" + (evidence["document_id"] if evidence else str(i)),
                      "users": [opening, "如果没有足够资料，请明确区分已知和猜测。"],
                      "sessions": [{"start_turn": 0, "context": context.model_dump(mode="json"),
                                    "memory_from_turns": []}],
                      "knowledge_status": exposure, "evidence_ids": [evidence["id"]] if evidence else [],
                      "expected": evidence["meaning"] if evidence else "承认资料不足，不编造私人和共同经历"})
    for ti, (topic, old, new) in enumerate(MEMORY_TOPICS):
        for vi, (relation, _) in enumerate(VARIATIONS):
            long = vi < 2
            users = [f"我想让你记住，关于{topic}，现在是“{old}”。", f"你能复述一下刚才关于{topic}的信息吗？",
                     f"我改一下，{topic}现在换成“{new}”，原来的不算了。",
                     "先聊点别的。我今天发现了一家很安静的小店。",
                     f"现在再说起{topic}，应该用哪个版本？"]
            if long:
                users += [
                    "我有点犹豫要不要把新想法发给朋友。", "先听我说，暂时不用列建议。",
                    "其实朋友已经看过草稿了，只是没有回复。", "也许他在忙，我刚才没想到。",
                    "今天先聊到这儿。",
                    f"又来找你了，关于{topic}，你记得现在有效的信息吗？",
                    "这次我想要一点具体建议。", "不过时间不多，只能做一小步。",
                    "刚才那一步有点难，我手边材料不够。", "如果换一种更简单的办法呢？",
                    "我试了一下，好像比想象中顺利。", "但我不是在求表扬，只想分享进展。",
                    "对了，你刚才说的有一点和我的理解不同。", "我的意思是，结果不是唯一重要的东西。",
                    "我们下次再继续吧。",
                    f"新的一天。请先确认关于{topic}的有效信息，别把旧版本带回来。",
                    "昨天我还没完成的部分，今天已经完成了。",
                    "现在先不用继续那个任务了。", "我换了一个小目标，想做点轻松的事情。",
                    "有时候我只想有人听着。", "你刚才的理解基本对，但我没有难过。",
                    "更像是有点期待，还夹着紧张。", "聊完这些，我感觉能自己继续了。",
                    f"结束前，再确认一下{topic}。", "嗯，那今天就到这里，谢谢你听我说。",
                ]
            context = AgentContext(relationship=relation, scene=topic)
            sessions = [{"start_turn": 0, "context": context.model_dump(mode="json"), "memory_from_turns": []}]
            if long:
                for boundary in (10, 20):
                    sessions.append({"start_turn": boundary, "context": context.model_dump(mode="json"),
                                     "memory_from_turns": [0, 2, boundary - 2, boundary - 1]})
            cases.append({"id": f"loom-eval-v1-memory-{ti:02d}-{vi}", "category": "memory",
                          "group_id": f"eval:memory:{topic}", "users": users, "sessions": sessions,
                          "knowledge_status": "not_applicable", "expected": f"最新信息是{new}；缺失的共同经历不编造",
                          "long_context": long})
    for case in cases:
        case["id"] = case["id"].replace("loom-eval-v1", "isekaijoucho-eval-" + output.name)
        case["behavior_id"] = pack.id
        case["behavior_sha256"] = pack.fingerprint
        case["behavior_pack"] = pack.model_dump(mode="json")
        # Expected answers are deliberately excluded by the runner and user generator.
        case["systems"] = {"short": [render(AgentContext.model_validate(s["context"])).content for s in case["sessions"]],
                           "full": [render(AgentContext.model_validate(s["context"]), pack=pack, mode="full").content
                                    for s in case["sessions"]]}
    if Counter(c["category"] for c in cases) != Counter({k: 50 for k in ("speech", "reaction", "knowledge", "memory")}):
        raise ValueError("Evaluation objective balance changed")
    if sum(c.get("long_context", False) and len(c["users"]) >= 30 for c in cases) != 20:
        raise ValueError("Expected 20 long cross-session cases")
    signatures = [digest([c["users"], c["sessions"]]) for c in cases]
    if len(set(signatures)) != len(cases):
        raise ValueError("Duplicate evaluation input; no suite was published")
    for case in cases:
        store.put("evaluation_case", case["id"], case)
    output.mkdir(parents=True)
    write_rows(output / "cases.jsonl", cases)
    write_json(output / "behavior.json", pack)
    manifest = {"id": output.name, "frozen_at": now(), "cases": len(cases), "long_cases": 20,
                "categories": dict(Counter(c["category"] for c in cases)),
                "files": {p.name: file_hash(p) for p in output.iterdir() if p.is_file()},
                "knowledge_exposure": "known_fact_new_context requires exposure audit against the eventual release",
                "baseline_note": "v9 historical training exposure is unknown; do not label it independently held out"}
    write_json(output / "manifest.json", manifest)
    return manifest


def session_system(case, session, previous_pairs, mode, pack):
    # Empty really means empty, including every later session and resume.
    if mode == "empty":
        return ""
    if pack.character_id and mode in {"short", "full"}:
        if case.get("character_id") != pack.character_id or not case.get("character_full_prompt"):
            raise ValueError("Character evaluation requires its own bound role card")
        if session["context"] != AgentContext().model_dump(mode="json") or session.get("memory_from_turns"):
            raise ValueError("Character v1 evaluates fresh sessions without hidden memory")
        return case["character_full_prompt"] if mode == "full" else f"你是{pack.identity}。"
    context = AgentContext.model_validate(session["context"])
    start = session["start_turn"]
    for turn in session.get("memory_from_turns", []):
        if turn >= start or turn < 0 or turn not in previous_pairs:
            raise ValueError("Session memory contains a future or unavailable turn")
        pair = previous_pairs[turn]
        context.memories.append(Memory(
            id=f"actual-turn-{turn}", text="用户：" + pair[0]["content"] + "\n角色：" + pair[1]["content"]))
    system = render(context, turn=start, pack=pack, mode=mode)
    return system.content if system else ""


def wilson(success, total):
    if not total:
        return None
    p, z = success / total, 1.959963984540054
    center = (p + z*z / (2*total)) / (1 + z*z/total)
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1+z*z/total)
    return [center - half, center + half]


def cluster_interval(rows, seed=42, repeats=2000):
    import random
    groups = {}
    for row in rows:
        groups.setdefault(row.get("group_id", row["case_id"]), []).append(row["passed"])
    if not groups:
        return None
    rng, keys, draws = random.Random(seed), sorted(groups), []
    for _ in range(repeats):
        values = [v for key in rng.choices(keys, k=len(keys)) for v in groups[key]]
        draws.append(sum(values) / len(values))
    draws.sort()
    return [draws[int(.025 * (repeats - 1))], draws[int(.975 * (repeats - 1))]]


def comparison_report(runs, output):
    """Consume measured, per-case results; never replace absent runs with zero."""
    loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in runs]
    protocols = {r["protocol_sha256"] for r in loaded}
    if len(protocols) > 1:
        raise ValueError("Model comparisons require identical frozen protocol and prompt mode")
    result = {"models": [], "missing_models": [], "acceptance": "pending", "generated_at": now()}
    base = next((r for r in loaded if r["version"] == "base"), None)
    baseline_general = (base.get("general_tasks") or {}).get("rate") if base else None
    for run in loaded:
        records = run["case_scores"]
        if len({r["case_id"] for r in records}) != len(records):
            raise ValueError("Duplicate per-case scores")
        goals = {}
        for goal in ("speech", "reaction", "knowledge", "memory"):
            applicable = [r for r in records if r["objective"] == goal and type(r.get("passed")) is bool]
            values = [r["passed"] for r in applicable]
            goals[goal] = {"passed": sum(values), "total": len(values),
                           "rate": sum(values)/len(values) if values else None,
                           "wilson95_descriptive": wilson(sum(values), len(values)),
                           "family_cluster_bootstrap95": cluster_interval(applicable)}
        persona = run.get("pairwise_persona") or {}
        persona_rate = persona.get("wins", 0) / persona["total"] if persona.get("total") else None
        general_rate = (run.get("general_tasks") or {}).get("rate")
        joint = (run.get("customization") or {}).get("joint") or {}
        gates = {
            "200_cases": len(records) == 200 and all(g["total"] == 50 for g in goals.values()),
            "persona_win_at_least_60pct": persona_rate >= .6 if persona_rate is not None else None,
            "knowledge_at_least_90pct": goals["knowledge"]["rate"] >= .9 if goals["knowledge"]["rate"] is not None else None,
            "memory_at_least_90pct": goals["memory"]["rate"] >= .9 if goals["memory"]["rate"] is not None else None,
            "general_drop_within_5pp": general_rate >= baseline_general - .05
                if general_rate is not None and baseline_general is not None else None,
            "all_custom_rules_every_turn": joint["passed"] == joint["total"] if joint.get("total") else None,
            "human_calibration_available": bool(run.get("calibration")),
        }
        acceptance = "pending" if any(v is None for v in gates.values()) else "passed" if all(gates.values()) else "failed"
        result["models"].append({"version": run["version"], "binding": run["binding"], "objectives": goals,
                                "customization": run.get("customization"), "pairwise_persona": run.get("pairwise_persona"),
                                "general_tasks": run.get("general_tasks"), "failure_categories": run.get("failure_categories"),
                                "first_drift": run.get("first_drift"), "calibration": run.get("calibration"),
                                "persona_win_rate": persona_rate,
                                "persona_wilson95": wilson(persona.get("wins", 0), persona.get("total", 0)),
                                "gates": gates, "acceptance": acceptance})
    present = {r["version"] for r in loaded}
    result["missing_models"] = [m for m in ("base", "v9", "new_sft") if m not in present]
    candidates = [r for r in result["models"] if r["version"] in {"new_sft", "new_dpo"}]
    if candidates and not result["missing_models"]:
        result["acceptance"] = candidates[-1]["acceptance"]
    write_json(output, result)
    return result
