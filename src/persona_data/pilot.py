"""A bounded, source-grounded body review. Lyric requirements are never silently filled."""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from pydantic import Field

from .build import choose_evidence
from .engine import emit
from .generator import CodexCLI, Tokenizer
from .lf_bridge import validate_llamafactory
from .models import AdapterError, Message, StrictModel, digest, now
from .quality import atomic_json, compact, similarity
from .store import Store


class Pattern(StrictModel):
    id: str
    source_expression: str
    chinese_rendering: str
    context: str
    evidence_id: str


class RoleProfile(StrictModel):
    rules: list[str]
    patterns: list[Pattern]


class PilotCandidate(StrictModel):
    slot_id: int
    scenario: str
    evidence_ids: list[str]
    style_pattern_ids: list[str]
    messages: list[Message]


class PilotBatch(StrictModel):
    samples: list[PilotCandidate]


class PilotJudgment(StrictModel):
    slot_id: int
    accepted: bool
    grounding: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    character_fit: int = Field(ge=1, le=5)
    context_fit: int = Field(ge=1, le=5)
    reason: str


class PilotReviews(StrictModel):
    reviews: list[PilotJudgment]


def read_recipe(path):
    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if recipe.get("target") != 100 or recipe.get("pilot_only") is not True:
        raise ValueError("This review command is bounded to 100 samples; expansion needs a new approved recipe")
    if recipe.get("lyrics_status") != "pending_source_text":
        raise ValueError("This version produces body-only review drafts, not completed lyric samples")
    if not recipe.get("system_prompt") or len(recipe["system_prompt"]) > 100:
        raise ValueError("Review system_prompt must contain 1-100 characters")
    actual = Counter()
    for split, topics in recipe["split_topics"].items():
        if split not in {"train", "validation", "test"} or any(not isinstance(n, int) or n < 0 for n in topics.values()):
            raise ValueError("Invalid review allocation")
        actual.update(topics)
    if dict(actual) != recipe["topic_counts"] or sum(actual.values()) != 100:
        raise ValueError("Review topic quotas must total exactly 100")
    return recipe


def make_slots(recipe, previous):
    slots = []
    for split in ("train", "validation", "test"):
        for topic, count in recipe["split_topics"][split].items():
            for _ in range(count):
                number = len(slots)
                slots.append({"slot_id": number, "split": split, "topic": topic,
                              "multi_turn": number % 4 == 0})
    comparisons, used = {}, set()
    old_daily = [r for r in previous if r["candidate"].get("category") == "daily"]
    postcard = next((r for r in old_daily if any("明信片" in m["content"] and "昨天" in m["content"]
                                               for m in r["candidate"]["messages"] if m["role"] == "user")), None)
    for slot in slots:
        if len(comparisons) == 20 or slot["topic"] != "daily" or slot["split"] != "train":
            continue
        length = 4 if slot["multi_turn"] else 2
        choices = ([postcard] if postcard and length == 2 and postcard["id"] not in used else []) + old_daily
        old = next((r for r in choices if r and r["id"] not in used
                    and len(r["candidate"]["messages"]) == length), None)
        if old:
            slot["user_messages"] = [m["content"] for m in old["candidate"]["messages"] if m["role"] == "user"]
            comparisons[str(slot["slot_id"])] = {"sample_id": old["id"], "messages": old["candidate"]["messages"]}
            used.add(old["id"])
    return slots, comparisons


def create_profile(teacher, evidence, splits, character_name):
    styles = [e for e in evidence if e["kind"] == "style" and splits[e["version_id"]] == "train"]
    if len(styles) < 5:
        raise AdapterError("insufficient_evidence", "Need at least five training style excerpts")
    prompt = (
        f"为中文角色对话整理一份克制、可核对的说话参考。角色是{character_name}。只用下面本人发言。"
        "旧数据的问题是温柔导师式安慰、光与颜色比喻过多。新版侧重闲聊的即时反应、亲近接话、"
        "有语境的轻快玩笑，而不是给人讲道理。不要把舞台文案的诗意推广到日常。"
        "rules写5至8条简短可执行规则。patterns写4至6种原文确实支持的表达，id用p1、p2等。"
        "source_expression必须是某条quote中的短小连续原文，不改写日文；chinese_rendering是自然短中文的"
        "语用对应，context说明何时适合。它们只是有据表达，不宣称都是高频口头禅。"
        "不要复制歌词，不把别人的发言或歌词当本人日常语言。不要写事实、爱好或经历规则。\n"
        + json.dumps(styles, ensure_ascii=False)
    )
    profile = teacher.generate(prompt, RoleProfile).model_dump()
    valid = {e["id"]: e for e in styles}
    if len({p["id"] for p in profile["patterns"]}) != len(profile["patterns"]):
        raise AdapterError("profile_invalid", "Repeated pattern IDs")
    for pattern in profile["patterns"]:
        ref = valid.get(pattern["evidence_id"])
        if not ref or not pattern["source_expression"] or pattern["source_expression"] not in ref["quote"]:
            raise AdapterError("profile_invalid", "Pattern is not a contiguous training-source expression")
    profile["evidence_ids"] = sorted({p["evidence_id"] for p in profile["patterns"]})
    profile["system_prompt_in_training"] = False
    return profile


def evidence_for_slots(pool, slots, build_id):
    chosen = choose_evidence(pool, 42, build_id, slots[0]["split"], slots[0]["slot_id"])
    topics = {s["topic"] for s in slots}
    expressions = []
    if "peers" in topics:
        expressions.append(r"花譜|春猿火|理芽|幸祜")
    if "works" in topics:
        expressions.append(r"曲|歌|专辑|作品|绘画")
    if "updates" in topics:
        expressions.append(r"发行|发表|公告|发布|举办")
    focused = [e for e in pool if e["kind"] == "facts" and any(re.search(p, e["meaning"]) for p in expressions)]
    focused.sort(key=lambda e: (e.get("attribution") != "first_person", digest(e["id"])))
    merged = {e["id"]: e for e in focused[:14] + chosen}
    return list(merged.values())[:30]


def prompt_for_batch(config, recipe, profile, evidence, slots, previous):
    return (
        "生成中文角色对话审阅稿，角色为ヰ世界情緒的公开表达演绎。正文像熟悉的听众之间聊天，"
        "而不是通用心理咨询或写作老师。先回应具体细节、即时情绪，再自然接一句；"
        "不要总说‘可以试着’‘不必急着’‘先……再……’，不要不请自来地给人生建议。"
        "普通回答15至60字，最多120字符。情绪自然，有时俏皮、有时认真；不固定用（笑）、"
        "反问、日文或感叹词。可少量保留profile里有据的日文短语和本人公开使用的成员称呼。"
        "不要为了像角色硬塞歌名、成员名、拟声词、比喻，不得把别人发言移给本人。"
        "歌词原文当前缺失：这一批只写正文，不唱词、不造歌词、不写♪、占位符或‘唱词待补’。"
        "每个slot必须对应一条，slot_id原样返回。multi_turn=true时恰好2轮4消息，否则1轮2消息。"
        "有user_messages时必须逐字保留每个user消息并重写所有assistant；否则自行设计新情境。"
        "daily为日常接话；works谈有依据的歌曲/创作；peers自然聊已公开成员互动；"
        "updates回答指定历史公开动态，不冒充今天刚做的事；uncertainty自然纠正不明信息或错误前提。"
        "每条给不同scenario。歌词、传记和事实只能来自所给evidence，不能记忆补全；"
        "在对话里谈自己用我，不能第三人称解说自己。不宣称现实本人正在联系用户。"
        "重写反馈若曾把少量日语或有依据的成员名＋ちゃん一律判错，那是旧审核规则错误，不采纳这种建议；"
        "真正生硬、与语境无关或无来源的称呼仍应改正。"
        "evidence_ids只列实际使用的本批事实证据；纯日常可为空。style_pattern_ids至少列一个"
        "实际参考的profile.patterns.id，代表共享表达依据，不代表共享个人事实。"
        "已知事件、偏好、作品关系均需本批证据支持，不能把旧事改成昨天/今天。"
        "同一真实事件可以不同角度自然接话，但不重复复述同一个故事凑数。"
        "avoid_dialogues是已接受的对话；即使改写用词，也不能重复其中相同问题和相同答案。不要输出system。\n"
        + json.dumps({"character": config.character.name, "profile": {k: v for k, v in profile.items()
                      if k != "evidence_ids"}, "evidence": evidence, "slots": slots,
                      "avoid_scenarios": [r["candidate"]["scenario"] for r in previous][-100:],
                      "avoid_dialogues": [r["candidate"]["messages"] for r in previous][-100:]}, ensure_ascii=False)
    )


def check_candidate(candidate, slot, evidence, patterns, existing, maximum):
    errors = []
    if candidate.slot_id != slot["slot_id"]:
        errors.append("foreign_slot")
    messages = candidate.messages
    expected = 4 if slot["multi_turn"] else 2
    if len(messages) != expected or any(m.role != ("user" if i % 2 == 0 else "assistant")
                                       for i, m in enumerate(messages)):
        errors.append("turn_order")
    if slot.get("user_messages") is not None and [m.content for m in messages if m.role == "user"] != slot["user_messages"]:
        errors.append("comparison_prompt_changed")
    if not set(candidate.evidence_ids) <= evidence:
        errors.append("foreign_fact_evidence")
    if slot["topic"] in {"works", "peers", "updates"} and not candidate.evidence_ids:
        errors.append("missing_fact_evidence")
    if not candidate.style_pattern_ids or not set(candidate.style_pattern_ids) <= patterns:
        errors.append("missing_style_evidence")
    answers = [m.content for m in messages if m.role == "assistant"]
    if any(not a.strip() or len(a) > maximum for a in answers):
        errors.append("reply_length")
    if any(re.search(r"<think>|</think>|<[|]im_|♪|♫|唱词待补|歌词待补", m.content) for m in messages):
        errors.append("unexpected_control_or_lyrics")
    joined = "\n".join(answers)
    if len(re.findall(r"[\u4e00-\u9fff]", joined)) < 5:
        errors.append("not_chinese")
    for old in existing:
        body = "\n".join(m["content"] for m in old["candidate"]["messages"] if m["role"] == "assistant")
        if compact(body) == compact(joined) or similarity(body, joined) >= .72:
            errors.append("duplicate_body")
            break
    return errors


def teacher_batch(teacher, config, profile, plan):
    response = teacher.generate(plan["prompt"], PilotBatch)
    wanted = {s["slot_id"] for s in plan["slots"]}
    grouped = {}
    for candidate in response.samples:
        if candidate.slot_id in wanted:
            grouped.setdefault(candidate.slot_id, []).append(candidate)
    candidates = [items[0] for items in grouped.values() if len(items) == 1]
    if not candidates:
        return [], {}
    review_prompt = (
        "独立审核中文角色正文。每条返回对应slot_id。无工具、无外部知识，只依据提供资料。"
        "grounding检查实际个人事实是否由本批evidence支持；style patterns为训练来源的共享语用参考，"
        "不是个人经历依据。naturalness检查短句自然、不是生硬翻译；character_fit检查本人参考表达的"
        "使用是否自然且适合语境，不因出现歌名或（笑）就给高分；context_fit检查是否真正回应用户。"
        "拒绝空泛鸡汤、擅自给建议、机械口头禅、日文乱夹、无根据的成员互动/昵称/偏好、"
        "第三人称解说自己、把采访旧事说成当前活动。平常问题允许朴素短答，不强求处处标新立异。"
        "检查本批候选之间及与avoid_dialogues之间的语义重复：同一个问题与同一个答案换说法仍算重复；"
        "重复条目context_fit最多3分，并说明应换话题。只共用事实来源但问题角度和回答信息不同则不算重复。"
        "歌词目前缺失，只审正文，不因缺少唱词扣分，但有自行编写/复制歌词必须拒绝。"
        "语言约定为中文为主、少量日语：原文支持的成员名＋ちゃん、短日语反应可以自然保留，不能按纯中文标准扣分。判断是否突兀或过量，不是见到日语就拒绝。四项各1至5，全部>=4且无明确错误才accepted=true。reason简短说明具体判断。\n"
        + json.dumps({"character": config.character.name, "profile": {k: v for k, v in profile.items()
                      if k != "evidence_ids"}, "evidence": plan["evidence"],
                      "candidates": [c.model_dump() for c in candidates],
                      "avoid_dialogues": plan.get("avoid_dialogues", [])}, ensure_ascii=False)
    )
    result = teacher.generate(review_prompt, PilotReviews)
    reviews = {}
    for review in result.reviews:
        prior = reviews.get(review.slot_id)
        if prior is None or not review.accepted or min(review.grounding, review.naturalness,
                                                        review.character_fit, review.context_fit) < 4:
            reviews[review.slot_id] = review
    return candidates, reviews


def messages_for(candidate, recipe):
    return [{"role": "system", "content": recipe["system_prompt"]}, *candidate["messages"]]


def export_review(config, store, build_id, recipe, snapshot, profile, comparisons):
    root = Path(config.workspace) / "reviews" / build_id
    body_root = root / "body_only"
    body_root.mkdir(parents=True, exist_ok=True)
    rows = sorted(store.samples(build_id), key=lambda r: r["candidate"]["slot_id"])
    evidence = {e["id"]: e for e in store.evidence_for(config.character.id, snapshot["versions"])}
    review = []
    registry = {}
    for split in ("train", "validation", "test"):
        selected = [r for r in rows if r["split"] == split]
        (body_root / (split + ".jsonl")).write_text("".join(
            json.dumps({"messages": messages_for(r["candidate"], recipe)}, ensure_ascii=False) + "\n"
            for r in selected), encoding="utf-8")
        if selected:
            registry["persona_" + split] = {
                "file_name": split + ".jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
                "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                         "assistant_tag": "assistant", "system_tag": "system"},
            }
    atomic_json(body_root / "dataset_info.json", registry)
    for row in rows:
        candidate = row["candidate"]
        style_ids = {p["evidence_id"] for p in profile["patterns"] if p["id"] in candidate["style_pattern_ids"]}
        fact_ids = set(candidate["evidence_ids"])
        review.append({
            "number": candidate["slot_id"] + 1, "sample_id": row["id"], "split": row["split"],
            "topic": candidate["topic"], "messages": messages_for(candidate, recipe),
            "lyrics_status": "pending_source_text", "training_ready_for_requested_behavior": False,
            "fact_evidence_ids": sorted(fact_ids), "shared_style_evidence_ids": sorted(style_ids),
            "sources": [{"id": eid, "url": evidence[eid]["url"], "meaning": evidence[eid]["meaning"],
                         "scope": "shared_style" if eid in style_ids else "split_fact"}
                        for eid in sorted(fact_ids | style_ids)],
            "review": row["review"], "token_count": row["token_count"],
            "old_version": comparisons.get(str(candidate["slot_id"])),
        })
    atomic_json(root / "review.json", review)
    atomic_json(root / "provenance.json", {
        "samples": [{"sample_id": r["sample_id"], "number": r["number"], "split": r["split"],
                     "fact_evidence_ids": r["fact_evidence_ids"],
                     "shared_style_evidence_ids": r["shared_style_evidence_ids"]} for r in review],
        "profile": profile, "evidence": list(evidence.values()),
    })
    answer_lengths = [len(m["content"]) for r in review for m in r["messages"] if m["role"] == "assistant"]
    facts_seen = {eid for r in review for eid in r["fact_evidence_ids"]}
    styles_seen = {eid for r in review for eid in r["shared_style_evidence_ids"]}
    report = {
        "build_id": build_id, "status": "awaiting_lyrics_and_human_review", "body_count": len(rows),
        "target": 100, "full_requested_samples": 0, "lyrics_downloaded": 0,
        "topic_counts": dict(Counter(r["topic"] for r in review)),
        "splits": dict(Counter(r["split"] for r in review)),
        "multi_turn": sum(len(r["messages"]) == 5 for r in review),
        "assistant_replies": len(answer_lengths), "system_chars": len(recipe["system_prompt"]),
        "reply_chars": {"min": min(answer_lengths, default=0), "max": max(answer_lengths, default=0),
                        "within_15_60": sum(15 <= n <= 60 for n in answer_lengths)},
        "comparisons": sum(r["old_version"] is not None for r in review),
        "used_fact_evidence": len(facts_seen), "used_style_evidence": len(styles_seen),
        "snapshot": snapshot, "recipe": recipe, "machine_reviewed": True, "human_reviewed": False,
        "body_files": {p.name: digest(p.read_bytes()) for p in body_root.glob("*.jsonl")},
        "created_at": now(),
    }
    atomic_json(root / "manifest.json", report)
    cards = []
    for r in review:
        dialogue = "".join("<p class='" + m["role"] + "'><b>" + m["role"] + "</b> "
                           + html.escape(m["content"]) + "</p>" for m in r["messages"] if m["role"] != "system")
        old = ""
        if r["old_version"]:
            old = "<details><summary>旧回答对照</summary>" + "".join(
                "<p>" + html.escape(m["content"]) + "</p>" for m in r["old_version"]["messages"]
                if m["role"] == "assistant") + "</details>"
        sources = "".join("<li><a href='" + html.escape(s["url"], quote=True) + "'>" + html.escape(s["meaning"])
                          + "</a> · " + s["scope"] + "</li>" for s in r["sources"])
        cards.append("<article><h2>#" + str(r["number"]) + " · " + html.escape(r["topic"])
                     + " · " + r["split"] + "</h2>" + dialogue + old
                     + "<details><summary>来源与机器审核</summary><ul>" + sources + "</ul><p>"
                     + html.escape(r["review"]["reason"]) + "</p></details>"
                     + "<small>唱词待补 · 本条为正文审阅稿</small></article>")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ヰ世界情緒 · 100 条正文审阅</title><style>
body{font:16px/1.75 system-ui,sans-serif;background:#f5f3ef;color:#202431;max-width:900px;margin:40px auto;padding:0 20px}
h1{font-size:28px}h2{font-size:18px}article{background:white;padding:20px 26px;margin:18px 0;border-radius:12px}
.user{color:#526071}.assistant{border-left:3px solid #7066b5;padding-left:14px}small{color:#99612c}a{color:#514991}
summary{cursor:pointer}header{padding:10px 4px}
</style><header><h1>ヰ世界情緒 · 新版正文审阅</h1>
<p>短回复、自然接话、公开作品与成员互动。全部为合成对话。机器审核通过不代表人物还原已获人工确认。</p>
<p><strong>歌词原文未下载：这里没有满足“每条结尾唱一句”的完整样本。唱词待有可处理的原文后补入。</strong></p>
</header>""" + "".join(cards) + "</html>"
    (root / "review.html").write_text(page, encoding="utf-8")
    return root, report


def run_pilot(config, recipe_path):
    recipe = read_recipe(recipe_path)
    store = Store(config.workspace)
    token = None
    build_id = None
    try:
        base = store.build(recipe["base_build"])
        if not base or base["character"] != config.character.id:
            raise AdapterError("missing_base", "Review base build not found for selected character")
        documents = store.selected_documents(config)
        available = {d["id"] for d in documents}
        versions = base["snapshot"]["versions"]
        if not set(versions) <= available:
            raise AdapterError("source_selection_changed", "Base evidence contains disabled or missing sources")
        splits = {v: base["snapshot"]["splits"][v] for v in versions}
        evidence = store.evidence_for(config.character.id, versions)
        slots, comparisons = make_slots(recipe, store.samples(recipe["base_build"]))
        snapshot = {"versions": versions, "splits": splits,
                    "clusters": base["snapshot"]["clusters"],
                    "evidence_ids": sorted(e["id"] for e in evidence),
                    "sources": [s.model_dump() for s in config.selected()],
                    "recipe_hash": digest(recipe), "pipeline": "body-review-v3",
                    "model": config.generation.model, "effort": config.generation.reasoning_effort,
                    "tokenizer": config.generation.tokenizer_path, "max_tokens": config.generation.max_tokens,
                    "seed": config.generation.seed}
        build_id = digest(snapshot)[:24]
        old = store.build(build_id)
        teacher = CodexCLI(config.generation, config.workspace)
        profile = old["profile"] if old and old["profile"] else create_profile(teacher, evidence, splits, config.character.name)
        store.save_build(build_id, config.character.id, snapshot, 100, profile=profile)
        token = Tokenizer(config.generation)
        patterns = {p["id"] for p in profile["patterns"]}
        for attempt in range(1, 5):
            accepted = store.samples(build_id)
            done = {r["candidate"]["slot_id"] for r in accepted}
            if len(done) == 100:
                break
            plans = []
            for split in ("train", "validation", "test"):
                pending = [s for s in slots if s["split"] == split and s["slot_id"] not in done]
                pool = [e for e in evidence if splits[e["version_id"]] == split]
                for offset in range(0, len(pending), config.generation.batch_size):
                    group = pending[offset:offset + config.generation.batch_size]
                    group_ids = {s["slot_id"] for s in group}
                    rejected = {r["candidate"]["slot_id"]: r["review"].get("reason", "")
                                for r in store.samples(build_id, accepted=False)
                                if not r["accepted"] and r["candidate"]["slot_id"] in group_ids}
                    fingerprint = digest([build_id, attempt, sorted(group_ids), rejected])
                    cached = store.job(config.character.id, "review_batch_v3", fingerprint)
                    if cached:
                        plans.append((fingerprint, cached["state"]))
                        continue
                    chosen = evidence_for_slots(pool, group, build_id)
                    plan = {"slots": group, "evidence": chosen,
                            "avoid_dialogues": [r["candidate"]["messages"] for r in accepted][-100:],
                            "prompt": prompt_for_batch(config, recipe, profile, chosen, group, accepted)
                            + "\n重写轮次：" + str(attempt) + "。避免重复此前问题：" + json.dumps(rejected, ensure_ascii=False)}
                    store.save_job(config.character.id, "review_batch_v3", fingerprint, plan, job_id=fingerprint)
                    plans.append((fingerprint, plan))
            for start in range(0, len(plans), config.generation.parallel_batches):
                chunk = plans[start:start + config.generation.parallel_batches]
                with ThreadPoolExecutor(max_workers=config.generation.parallel_batches) as executor:
                    futures = [executor.submit(teacher_batch, teacher, config, profile, plan) for _, plan in chunk]
                    for (fingerprint, plan), future in zip(chunk, futures):
                        candidates, reviews = future.result()
                        counts = token.count([messages_for(c.model_dump(), recipe) for c in candidates]) if candidates else []
                        slot_map = {s["slot_id"]: s for s in plan["slots"]}
                        for candidate, count in zip(candidates, counts):
                            if candidate.slot_id in done:
                                continue
                            slot = slot_map[candidate.slot_id]
                            errors = check_candidate(candidate, slot, {e["id"] for e in plan["evidence"]},
                                                     patterns, accepted, recipe["max_reply_chars"])
                            judgment = reviews.get(candidate.slot_id)
                            if not judgment or not judgment.accepted or min(
                                judgment.grounding, judgment.naturalness, judgment.character_fit, judgment.context_fit
                            ) < 4:
                                errors.append("teacher_rejected_or_missing")
                            if count > config.generation.max_tokens:
                                errors.append("token_limit")
                            payload = candidate.model_dump() | {
                                "topic": slot["topic"], "lyrics_status": "pending_source_text",
                                "category": "daily" if slot["topic"] == "daily" else
                                            "uncertainty" if slot["topic"] == "uncertainty" else "facts",
                            }
                            review = (judgment.model_dump() if judgment else {"reason": "No review"}) | {
                                "reasons": errors, "review_type": "machine", "reviewer": config.generation.model,
                            }
                            sid = store.save_sample(build_id, slot["split"], payload, review, not errors, count)
                            if not errors:
                                done.add(candidate.slot_id)
                                accepted.append({"id": sid, "candidate": payload, "split": slot["split"]})
                        store.save_job(config.character.id, "review_batch_v3", fingerprint, plan,
                                       status="completed", job_id=fingerprint)
                        emit("review_pilot_batch", accepted=len(done), target=100, attempt=attempt, build_id=build_id)
                        export_review(config, store, build_id, recipe, snapshot, profile, comparisons)
        root, report = export_review(config, store, build_id, recipe, snapshot, profile, comparisons)
        validate_llamafactory(config, root / "body_only")
        store.save_build(build_id, config.character.id, snapshot, 100,
                         status="awaiting_lyrics_and_human_review" if report["body_count"] == 100 else "insufficient_quality")
        return {"build_id": build_id, "body_count": report["body_count"], "full_requested_samples": 0,
                "status": store.build(build_id)["status"], "output": str(root)}
    except BaseException as exc:
        if build_id and store.build(build_id):
            store.save_build(build_id, config.character.id, snapshot, 100, status="paused")
            store.event(config.character.id, "_review_pilot", "codex_cli", "",
                        getattr(exc, "code", type(exc).__name__), str(exc))
        raise
    finally:
        if token:
            token.close()
        store.close()
