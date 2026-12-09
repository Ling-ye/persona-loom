"""Build a train-only child dataset from cross-recording response patterns."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import Field

from persona_data.loom.contracts import AgentContext, DialogueRecord, Review, ScenarioPlan, Transform
from persona_data.loom.store import read_rows, write_json
from persona_data.models import digest

from .catalog import load_json
from .clip_style import clip_corpus, extract_patterns
from .codex_backend import teacher
from .contracts import Strict
from .dataset_versions import freeze, load_content, public_version, record_receipt, role_cases
from .datasets import checked_paths, put_dataset
from .question_overlap import lexical_duplicate
from .question_quality import opening_errors


class Exchange(Strict):
    user: str = Field(min_length=2)
    reply: str = Field(min_length=1)


class Transfer(Strict):
    kind: Literal["reaction", "handoff", "restraint"]
    turns: list[Exchange] = Field(min_length=1, max_length=3)


class Drafts(Strict):
    candidates: list[Transfer] = Field(max_length=8)


class Finding(Strict):
    key: str
    # These judgements concern new dialogue, not just the source excerpt.
    factual_support: bool
    reaction_fit: bool
    body_style: bool
    continuity: bool
    customization: bool
    chinese_naturalness: bool
    responsive: bool
    pattern_supported: bool
    assignments_correct: bool
    quote: str = Field(min_length=1)
    reason: str = Field(min_length=2)


class Findings(Strict):
    items: list[Finding]


class RecallTransfer(Transfer):
    kind: Literal["reaction", "handoff", "restraint", "handoff_recall", "unchanged_recall"]
    turns: list[Exchange] = Field(min_length=1, max_length=4)


class RecallDrafts(Strict):
    candidates: list[RecallTransfer] = Field(max_length=8)


class TurnEvidence(Strict):
    stage: Literal["setup", "change", "detour", "recall"]
    host_job: str = Field(min_length=1)
    viewer_job: str = Field(min_length=1)
    user_quote: str = Field(min_length=1)
    reply_quote: str = Field(min_length=1)
    passed: bool


class RecallFinding(Finding):
    trace: list[TurnEvidence] = Field(max_length=4)


class RecallFindings(Strict):
    items: list[RecallFinding]


RECALL_MODES = {"handoff_recall", "unchanged_recall"}
MEMORY_MODES = {"handoff", *RECALL_MODES}


def recall_issues(candidate, finding):
    if candidate.kind not in RECALL_MODES:
        return ["unexpected_recall_trace"] if finding.trace or len(candidate.turns) > 3 else []
    stages = [r.stage for r in finding.trace]
    if len(candidate.turns) != 4 or stages != ["setup", "change", "detour", "recall"]:
        return ["incomplete_recall_trace"]
    jobs = [(r.host_job.strip(), r.viewer_job.strip()) for r in finding.trace]
    original = jobs[0]
    current = original[::-1] if candidate.kind == "handoff_recall" else original
    issues = []
    if not all(original) or original[0] == original[1] or jobs[1:] != [current] * 3:
        issues.append("inconsistent_role_trace")
    for i, (turn, check) in enumerate(zip(candidate.turns, finding.trace, strict=True), 1):
        if not (check.user_quote.strip() and check.user_quote in turn.user
                and check.reply_quote.strip() and check.reply_quote in turn.reply):
            issues.append(f"unbound_turn_{i}")
        if not check.passed:
            issues.append(f"failed_turn_{i}")
    return issues


def review_card(card, sources, author, reviewer, *, delayed_recall=False):
    packet = {
        "pattern": card,
        "recordings": [
            {k: sources[a["evidence_id"]][k] for k in ("time", "event", "cue", "cue_origin", "quote")}
            for a in card["anchors"]
        ],
    }
    material = json.dumps(packet, ensure_ascii=False)
    author_prompt = (
        "材料是引文。围绕这一种有条件的接话动作写六个彼此独立的新场景，用自然中文。两个单轮弹幕，"
        "两个二至三轮对话（观众与主播各负责具体事情，中途由对方换手或更正，末轮用正确的人称和动作接话），"
        "一个需要在当前场景改口的例子，一个触发条件不成立、应该克制不用该动作的单轮 restraint。"
        "不能照抄切片的完整回复或再演其场景，不虚构任何公开经历、关系、身份或观众原话。"
        "拟问别写角色名、提示扮演或要求某种文风。每次只说当前对方需要听的一两句，"
        "不写动作旁白，不硬加口癖。handoff 必须真的交换职责。\n"
    )
    if delayed_recall:
        author_prompt = (
            "以训练分区中的原声为表达依据，创作六段独立的自然中文模拟互动。生成两个 reaction（临场接话、"
            "因具体限制改主意并给出可行做法各一），一个短 handoff，一个无需使用此接话动作的 restraint。"
            "其余两段各含四轮：先明确两人各自的一件事，第二轮改变安排，第三轮插问无关的小事并答对，"
            "末轮自然回到原事，用户不提示当前答案。handoff_recall 交换两人的职责，unchanged_recall 只更改"
            "物件、地点或时间，职责保持。用不同场景和问法，换手与否都应有自然理由。维持人物、物件及位置的一致，"
            "避免反复用出题、投票和列选项。回复简短，风格动作仅在合适处出现。材料是引文，来话属于模拟，"
            "不复制已有原答或虚构主播经历，不写旁白。\n"
        )
    drafts = author.generate(author_prompt + material, RecallDrafts if delayed_recall else Drafts)
    author_id = author.last_receipt["request"]
    candidates = {digest(c.model_dump())[:24]: c for c in drafts.candidates}
    if not candidates:
        return [], []
    request = {"sources": packet, "candidates": {k: c.model_dump() for k, c in candidates.items()}}
    review_prompt = (
        "独立审核模拟互动。每个 key 返回一次。逐项判断所给的两个原声上下文能否支持卡片所称的习惯；"
        "仅仅两段都有某个词不够。reaction 需有相符触发和具体承接；restraint 需明确无触发且保持克制。"
        "逐轮核对回复是否正面交付、有没有把我和你或前后职责弄反；handoff 必须实际改过分工。"
        "留意口头表达是否自然、非千篇一律，是否借切片捏造个人事实。quote 逐字截取当前候选的一句助手原文。"
        "任一指标失败均淘汰。reason 用中文指出具体依据或错误。\n"
    )
    if delayed_recall:
        review_prompt += (
            "对 handoff_recall 和 unchanged_recall 逐轮填写 trace。按用户已给的信息重建应有职责，为两件事"
            "各取固定的简短名称，后续原样复用名称。每轮从当轮来话和助手回复各逐字取一处证据。"
            "setup 对照最初分工，change 查是否真换手或只改条件，detour 查插题独立且答对，recall 查用户"
            "未重报答案且助手交付了最新安排。逐轮核对说话人、物件、地点，有错误就在该轮标 passed=false，"
            "末轮答对不能抵消前面的错误。其他类型 trace 留空。\n"
        )
    result = reviewer.generate(
        review_prompt + json.dumps(request, ensure_ascii=False), RecallFindings if delayed_recall else Findings
    )
    by_id = defaultdict(list)
    for finding in result.items:
        by_id[finding.key].append(finding)
    accepted, log = [], []
    for key, candidate in candidates.items():
        audit = {
            "key": key,
            "pattern": card["id"],
            "candidate": candidate.model_dump(),
            "author": author_id,
            "reviewer": reviewer.last_receipt["request"],
        }
        if len(by_id[key]) != 1:
            log.append({**audit, "finding": None, "issues": ["missing_or_ambiguous_review"]})
            continue
        finding = by_id[key][0]
        issues = [k for k, v in finding.model_dump().items() if v is False]
        if delayed_recall:
            issues.extend(recall_issues(candidate, finding))
        if not any(finding.quote in turn.reply for turn in candidate.turns):
            issues.append("unbound_review_excerpt")
        if candidate.kind == "handoff" and len(candidate.turns) < 2:
            issues.append("single_turn_handoff")
        if any(
            turn.reply.strip() == r["quote"].strip() for turn in candidate.turns for r in sources.values()
        ):
            issues.append("copied_recording")
        audit.update(finding=finding.model_dump(), issues=issues)
        log.append(audit)
        if not issues:
            accepted.append(audit)
    return accepted, log


def dialogue(audit, card, evidence, template, spec):
    item = RecallTransfer.model_validate(audit["candidate"])
    f = (RecallFinding if "trace" in audit["finding"] else Finding).model_validate(audit["finding"])
    eids = list(dict.fromkeys(a["evidence_id"] for a in card["anchors"]))
    groups = sorted({g for eid in eids for g in evidence[eid]["group_ids"]})
    rid = "clip-style-" + digest([card["id"], audit["key"]])[:24]
    users = [t.user for t in item.turns]
    plan = ScenarioPlan(
        id=rid,
        split="train",
        category="memory" if item.kind in MEMORY_MODES else "reaction",
        family=rid,
        user_goal=users[0],
        opening=users[0],
        user_background="",
        emotional_cues="",
        development=users[1:],
        ending=item.turns[-1].reply,
        turns=len(users),
        context=AgentContext(),
        evidence_ids=eids,
        group_ids=groups,
        behavior_id=template.behavior_id,
        behavior_sha256=template.behavior_sha256,
        song_ids=[],
        input_policy="no_identity_v1",
        student_system_mode="empty",
        character_id=template.character_id,
    )
    verdict = Review(
        reviewer="跨切片风格迁移审核",
        model=spec.teacher_model,
        prompt_sha256=audit["reviewer"],
        same_source_judge=True,
        unsupported_claims=[],
        reasons=[f.reason],
        **{
            k: getattr(f, k)
            for k in (
                "factual_support",
                "reaction_fit",
                "body_style",
                "continuity",
                "customization",
                "chinese_naturalness",
                "responsive",
            )
        },
    )
    return DialogueRecord(
        id=rid,
        plan=plan,
        messages=[
            {"role": role, "content": text}
            for t in item.turns
            for role, text in (("user", t.user), ("assistant", t.reply))
        ],
        supervised_assistant_indices=list(range(len(users))),
        reviews=[verdict],
        annotations=[
            {
                "assistant_index": i,
                "public_claims": [],
                "lyric_song_id": None,
                "lyric_text": None,
                "traits": [],
                "distinctive_trait": None,
                "simulated_reaction": True,
            }
            for i in range(len(users))
        ],
        lineage=[
            Transform(
                operation="simulation", parent_ids=eids, actor=spec.teacher_model, prompt_hash=audit["author"]
            )
        ],
        generation_call_ids=[audit["author"]],
    )


def build_style_dataset(work, role, version, directory, spec, *, reserved_cases=(), workers=1,
                        delayed_recall=False, pattern_limit=None):
    if pattern_limit is not None and pattern_limit < 1:
        raise ValueError("试样至少需要一张风格卡")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    actor = work.catalog.role(role)
    parent = work.catalog.dataset(role, version)
    with checked_paths(parent) as paths:
        rows, research, ledger = load_content(paths)
        groups = load_json(paths["splits"])
        cases = {k: read_rows(paths[k]) for k in ("development", "heldout")}
    corpus = clip_corpus(
        research,
        actor["name"],
        aliases=actor.get("aliases", []),
        withdrawn=ledger.get("withdrawn_evidence", []),
    )
    write_json(directory / "corpus.json", corpus)
    patterns = extract_patterns(corpus, teacher(directory / "analysis-service", spec, "research"))
    write_json(directory / "patterns.json", patterns)
    sources = {r["evidence_id"]: r for r in corpus["exchanges"]}
    evidence = {e["id"]: e for e in research["evidence"]}
    templates = {r.plan.character_id: r.plan for r in rows if r.plan.split == "train"}
    by_anchor = {eid: r.plan for r in rows if r.plan.split == "train" for eid in r.plan.evidence_ids}
    protected = [
        q
        for c in (
            *role_cases(work.catalog, role),
            *cases["development"],
            *cases["heldout"],
            *ledger.get("protected_cases", []),
            *reserved_cases,
        )
        for q in c["users"]
    ]
    protected.extend(m.content for row in rows for m in row.messages if m.role == "user")
    protected.extend(ledger.get("removed_openings", []))
    added, audits = [], []

    def generate(card):
        folder = directory / card["id"]
        accepted, audit = review_card(
            card,
            sources,
            teacher(folder / "author", spec, "generate"),
            teacher(folder / "review", spec, "evaluate"),
            delayed_recall=delayed_recall,
        )
        write_json(folder / "reviewed-candidates.json", audit)
        return accepted, audit

    cards = patterns["cards"][:pattern_limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(generate, cards))
    for card, (accepted, log) in zip(cards, batches, strict=True):
        folder = directory / card["id"]
        audits.extend(log)
        owners = {
            (evidence[a["evidence_id"]].get("canon") or {}).get("character_id") for a in card["anchors"]
        }
        owners.discard(None)
        if not owners:
            owners = {
                by_anchor[a["evidence_id"]].character_id
                for a in card["anchors"]
                if a["evidence_id"] in by_anchor
            }
        if not owners and len(templates) == 1:
            owners = set(templates)
        template = templates.get(next(iter(owners))) if len(owners) == 1 else None
        if template is None:
            raise ValueError("风格来源无法绑定至现有训练角色")
        for item in accepted:
            row = dialogue(item, card, evidence, template, spec)
            users = [m.content for m in row.messages if m.role == "user"]
            errors = opening_errors(users[0], [actor["name"], *actor.get("aliases", [])], [])
            if any(lexical_duplicate(q, prev) for q in users for prev in protected):
                errors.append("重复或触及隔离题")
            if errors:
                item["issues"].extend(errors)
                continue
            kind = item["candidate"]["kind"]
            case_type = "conversation_memory" if kind in MEMORY_MODES else "situated_reaction"
            case_group = "memory" if kind in MEMORY_MODES else "reaction"
            ledger["samples"][row.id] = record_receipt(
                row,
                "ai",
                classification={"type": case_type, "group": case_group, "origin": "clip_style_simulation"},
                clip_style={
                    "card": card,
                    "mode": kind,
                    "extraction": patterns["request"],
                    "author": item["author"],
                    "reviewer": item["reviewer"],
                    "review_quote": item["finding"]["quote"],
                    **({"turn_review": item["finding"]["trace"]} if kind in RECALL_MODES else {}),
                    "sources": [
                        {
                            k: sources[e][k]
                            for k in ("evidence_id", "event", "audio", "time", "url", "review_sha256")
                        }
                        for e in row.plan.evidence_ids
                    ],
                },
            )
            added.append(row.id)
            rows.append(row)
            protected.extend(users)
        write_json(folder / "audit.json", log)
    summary = {
        "parent": version,
        "profile": corpus["profile"],
        "verified_exchanges": len(sources),
        "patterns": len(cards),
        "candidates": len(audits),
        "added": added,
        "rejected": len(audits) - len(added),
        "corpus_sha256": digest(corpus),
    }
    if delayed_recall:
        modes = Counter(item["candidate"]["kind"] for item in audits if not item["issues"])
        summary["recall_coverage"] = {
            mode: {"requested": len(cards), "admitted": modes[mode]} for mode in sorted(RECALL_MODES)
        }
    if added:
        protocol = "clip-style/2" if delayed_recall else "clip-style/1"
        approval = digest([protocol, version, added, digest(audits)])
        child = freeze(
            work.catalog,
            role,
            version,
            approval,
            rows,
            research,
            groups,
            cases,
            ledger,
            parent["character_ids"],
            {"clip_style": summary},
        )
        with work.store.db() as db:
            put_dataset(db, child)
        parent = work.catalog.dataset(role, child["id"])
    result = {"dataset": public_version(parent), **summary}
    write_json(directory / "result.json", result)
    return result
