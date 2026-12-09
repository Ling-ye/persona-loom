from types import SimpleNamespace

import pytest

from persona_loom.clip_style import ResponsePattern, validate_pattern
from persona_loom.clip_style_dataset import Drafts, Findings, review_card
from persona_loom.source_profiles import source_profile


def examples():
    return {
        "a": {
            "evidence_id": "a",
            "time": "10–12s",
            "event": "one",
            "audio": "aa",
            "cue": "场景甲",
            "cue_origin": "simulated",
            "quote": "等等，还是让它缓一缓。",
        },
        "b": {
            "evidence_id": "b",
            "time": "5–8s",
            "event": "two",
            "audio": "bb",
            "cue": "问题乙",
            "cue_origin": "host_readback",
            "quote": "先停，唉，换个办法。",
        },
    }


def pattern():
    return ResponsePattern(
        move="临时改口",
        trigger="有两个冲突的目标",
        response="说完第一反应再改口",
        avoid_when="任务只有一种做法",
        anchors=[{"evidence_id": "a", "span": "缓一缓"}, {"evidence_id": "b", "span": "换个办法"}],
    )


def test_pattern_binds_exact_quotes_and_independent_events_and_audio():
    data = examples()
    assert validate_pattern(pattern(), data)
    for key in ("audio", "event"):
        copied = {**data, "b": {**data["b"], key: data["a"][key]}}
        with pytest.raises(ValueError):
            validate_pattern(pattern(), copied)
    with pytest.raises(ValueError):
        validate_pattern(pattern(), {**data, "a": {**data["a"], "quote": "只有弹幕的字"}})


def test_automatic_source_profile_ignores_other_speakers_and_evaluation_material():
    e = {
        "document_id": "one",
        "speaker": "甲",
        "split": "train",
        "status": "eligible",
        "attribution": "first_person",
    }
    data = {
        "character": {"name": "甲"},
        "documents": [{"id": "one", "media_event": "one", "media_review": {"verified": True}}],
        "evidence": [e],
    }
    assert source_profile(data) == "live_host"
    for changed in ({"split": "test"}, {"speaker": "乙"}, {"status": "rejected"}):
        assert source_profile({**data, "evidence": [{**e, **changed}]}) == "general"


def test_independent_review_rejects_unbound_verdicts_copies_and_role_reversal():
    from persona_data.models import digest

    data = examples()
    candidate = {
        "kind": "handoff",
        "turns": [
            {"user": "我挂画，你扫地。", "reply": "那我来扫。"},
            {"user": "交换一下位置吧。", "reply": "我继续扫。"},
        ],
    }
    author = SimpleNamespace(
        last_receipt={"request": "author"}, generate=lambda p, s: Drafts(candidates=[candidate])
    )
    key = digest(candidate)[:24]
    judgement = dict(
        key=key,
        quote="我继续扫。",
        reason="换手后没有认领新的工作。",
        pattern_supported=True,
        assignments_correct=False,
        **{
            k: True
            for k in (
                "factual_support",
                "body_style",
                "continuity",
                "customization",
                "chinese_naturalness",
                "responsive",
                "reaction_fit",
            )
        },
    )
    reviewer = SimpleNamespace(
        last_receipt={"request": "review"}, generate=lambda p, s: Findings(items=[judgement])
    )
    card = {"id": "card", **pattern().model_dump()}
    accepted, audit = review_card(card, data, author, reviewer)
    assert not accepted and audit[0]["issues"] == ["assignments_correct"]
    judgement["quote"] = "不在回答里"
    accepted, audit = review_card(card, data, author, reviewer)
    assert not accepted and "unbound_review_excerpt" in audit[0]["issues"]
    judgement.update(quote="我继续扫。", key="wrong")
    accepted, audit = review_card(card, data, author, reviewer)
    assert not accepted and audit[0]["issues"] == ["missing_or_ambiguous_review"]


@pytest.mark.parametrize("kind,changed", [("handoff_recall", True), ("unchanged_recall", False)])
def test_recall_requires_four_grounded_turns_and_the_right_change(kind, changed):
    from persona_loom.clip_style_dataset import RecallTransfer, TurnEvidence, recall_issues

    turns = [
        {"user": "你卷毛线，我贴价签。", "reply": "好，我卷线。"},
        ({"user": "我想卷线，把价签给你。", "reply": "行，我贴。"} if changed else
         {"user": "改用白底价签，活儿照旧。", "reply": "行，你用白底的。"}),
        {"user": "顺口问句，一刻钟几分钟？", "reply": "十五分钟。"},
        {"user": "开工吧，咱俩各拿哪样？", "reply": "我拿价签，你拿线。" if changed else "我拿线，你拿价签。"},
    ]
    candidate = RecallTransfer(kind=kind, turns=turns)
    setup = ("卷线", "贴签")
    trace = []
    for i, (stage, turn) in enumerate(zip(("setup", "change", "detour", "recall"), turns, strict=True)):
        host, viewer = setup[::-1] if changed and i > 0 else setup
        trace.append(TurnEvidence(stage=stage, host_job=host, viewer_job=viewer, passed=True,
                                  user_quote=turn["user"], reply_quote=turn["reply"]))

    def issues(trace):
        return recall_issues(candidate, SimpleNamespace(trace=trace))

    assert issues(trace) == []
    assert issues(trace[:-1]) == ["incomplete_recall_trace"]
    wrong = list(trace)
    wrong[2] = trace[2].model_copy(update={"passed": False, "reply_quote": trace[3].reply_quote})
    assert issues(wrong) == ["unbound_turn_3", "failed_turn_3"]
    wrong[2] = trace[2].model_copy(update={"host_job": trace[2].viewer_job})
    assert issues(wrong) == ["inconsistent_role_trace"]
    opposite = candidate.model_copy(update={"kind": "unchanged_recall" if changed else "handoff_recall"})
    assert recall_issues(opposite, SimpleNamespace(trace=trace)) == ["inconsistent_role_trace"]


def test_large_corpus_batches_preserve_rows_and_mix_broadcasts():
    from persona_loom.clip_style import analysis_batches

    packet = [
        {"evidence_id": f"{event}{i}", "event": event, "quote": "录音片段" * 9}
        for event in ("morning", "evening", "weekend")
        for i in range(4)
    ]
    batches = list(analysis_batches(packet, character_limit=420))
    assert len(batches) > 1
    assert sorted(row["evidence_id"] for batch in batches for row in batch) == sorted(
        row["evidence_id"] for row in packet
    )
    assert all(len({row["event"] for row in batch}) >= 2 for batch in batches if len(batch) > 1)


def test_workbench_style_job_is_role_scoped_and_idempotent(monkeypatch, tmp_path):
    from threading import Event

    from persona_loom import clip_style_jobs as jobs

    started, release, done = Event(), Event(), Event()
    calls = []

    def build(work, role, version, folder, spec, *, delayed_recall):
        assert delayed_recall
        calls.append((role, version, spec.character))
        started.set()
        assert release.wait(5)
        return {"dataset": {"id": "child"}, "added": ["a"], "patterns": 1, "rejected": 2, "recall_coverage": {}}

    catalog = SimpleNamespace(role=lambda key: {"name": "主播"}, dataset=lambda role, ident: {"id": ident})
    work = SimpleNamespace(catalog=catalog, store=SimpleNamespace(home=tmp_path))
    monkeypatch.setattr(jobs, "build_style_dataset", build)
    save = jobs.write_json

    def observe(path, data):
        save(path, data)
        if data["status"] == "complete":
            done.set()

    monkeypatch.setattr(jobs, "write_json", observe)
    settings = jobs.StyleJob()
    assert jobs.submit(work, "one", "parent", settings)["status"] == "running"
    assert started.wait(5) and jobs.state(work, "one", "parent")["status"] == "running"
    assert jobs.state(work, "two", "parent")["status"] == "idle"
    assert jobs.submit(work, "one", "parent", settings)["status"] == "running"
    release.set()
    assert done.wait(5)
    assert jobs.state(work, "one", "parent")["dataset"] == "child"
    # The state write precedes release of the worker lock by a few instructions.
    from time import monotonic, sleep

    until = monotonic() + 3
    while jobs.submit(work, "one", "parent", settings)["status"] == "running" and monotonic() < until:
        sleep(0.01)
    assert calls == [("one", "parent", "主播")]
