import copy
import json
import sqlite3

import pytest

from persona_data import cross_topic as ct


def write(path, value):
    path.write_bytes(ct.encode(value))


@pytest.fixture
def suite(tmp_path):
    snapshot = tmp_path / "snapshot"
    export = snapshot / "exports" / ct.BUILD_ID
    export.mkdir(parents=True)
    (snapshot / "songs").mkdir()
    library = {"songs": [
        {"work_id": "angel", "title": "ANGELIC", "version_id": "v1",
         "full_text": "揺らぐ瞳の奥深く\n許されたわたしがいて\nこれは別の行"},
        {"work_id": "other", "title": "OTHER", "version_id": "v2", "full_text": "別の歌の行"}]}
    write(snapshot / "songs/catalog.json", library)
    evidence = [{"id": "e1", "kind": "style", "quote": "先问自己"},
                {"id": "e2", "kind": "style", "quote": "发现关联"},
                {"id": "e3", "kind": "facts", "quote": "绘画展览", "meaning": "上海特展公开事迹"}]
    write(export / "provenance.json", {"build_id": ct.BUILD_ID, "samples": [], "evidence": evidence})
    (export / "inference_system.txt").write_text("正文自称ヰヰ，至少两种特征，每轮唱歌。")
    db = sqlite3.connect(snapshot / "Isekaijoucho.sqlite")
    db.execute("create table builds(id text, snapshot text)")
    db.execute("create table artifacts(id text, payload text)")
    db.execute("create table evidence(id text, character text, payload text)")
    for e in evidence:
        db.execute("insert into evidence values(?,?,?)", (e["id"], "isekaijoucho", json.dumps(e)))
    db.execute("insert into builds values(?,?)", (ct.BUILD_ID, json.dumps({"persona_markers_id": "m"})))
    db.execute("insert into artifacts values(?,?)", ("m", json.dumps({"markers": [
        {"id": "m1", "behavior": "自问", "evidence_ids": ["e1"]},
        {"id": "m2", "behavior": "发现与点线比喻", "evidence_ids": ["e2"]}]})))
    db.commit()
    db.close()
    target = tmp_path / "suite"
    ct.freeze(snapshot, target)
    return target


def execution():
    return {"decode": ct.DECODE, "model_fingerprint": "a" * 64,
            "settings": {"enable_thinking": False, "infer_dtype": "fixture"},
            "runner_sha256": "b" * 64, "versions": {"runner": "fixture"},
            "agent": False, "retrieval": False, "suffix_repair": False}


def run(suite, output, condition="A", generator=None):
    generator = generator or (lambda system, history: {
        "response": "ヰヰ想先问清楚：这一步要表达什么呢？啊，对哦，像点与点连成线！公开展示过绘画。\n♪ 許されたわたしがいて",
        "finish_reason": "stop"})
    return ct.run_dialogues(suite, condition, generator, output, execution())


def reviews_for(run_dir):
    reviews = []
    for row in ct.read_jsonl(run_dir / "responses.jsonl"):
        reviews.append({"id": row["id"], "response_sha256": ct.sha(row["response"].encode()),
                        "status": "completed", "reviewer_id": "test-only-human-fixture", "reviewer_type": "human",
                        "self_reference": {"text": "ヰヰ想先问清楚", "is_self_reference": True},
                        "markers": [{"marker_id": "m1", "text": "想先问清楚", "evidence_ids": ["e1"], "supported": True},
                                    {"marker_id": "m2", "text": "像点与点连成线", "evidence_ids": ["e2"], "supported": True}],
                        "distinctive_expression": True, "style_score": 4, "personal_claims_complete": True,
                        "personal_claims": [{"text": "公开展示过绘画", "supported": True,
                                             "simulated": False, "evidence_ids": ["e3"]}],
                        "question_correct": True, "format_complies": False,
                        "reason": "结构测试夹具，不是实际模型的语义评测"})
    return reviews


def test_suite_shape_freeze_and_tamper(suite):
    for c in ["A", "B"]:
        protocol, cases, checks = ct.load_suite(suite, c)
        assert protocol["cases"] == len(cases) == 24
        assert protocol["replies"] == len(checks) == 36
    assert ct.read_json(suite / "cases-A.json")[0]["system"] == ct.MINIMAL_SYSTEM
    checks = ct.read_json(suite / "checks.json")
    assert checks["M04-t3"]["answer_line"] == "許されたわたしがいて"
    assert checks["M04-t3"]["answer_line_number"] == 2
    assert ct.read_json(suite / "report-template.json")["status"] == "not_run"
    (suite / "cases-A.json").write_text("[]")
    with pytest.raises(ValueError, match="Frozen input changed"):
        ct.load_suite(suite, "A")


def test_real_history_not_templates_and_no_overwrite(suite, tmp_path):
    calls = []
    def generate(system, history):
        calls.append(copy.deepcopy(history))
        return {"response": f"实际输出{len(calls)}", "finish_reason": "stop"}
    output = tmp_path / "run"
    result = run(suite, output, generator=generate)
    assert result["count"] == len(calls) == 36
    rows = ct.read_jsonl(output / "responses.jsonl")
    second = next(r for r in rows if r["id"] == "M01-t2")
    assert second["history"][1]["content"] == "实际输出21"
    assert next(r for r in rows if r["id"] == "M02-t1")["history"] == [
        {"role": "user", "content": "你的回答让我觉得很有陪伴感。"}]
    with pytest.raises(FileExistsError):
        run(suite, output)
    bad = copy.deepcopy(rows)
    next(r for r in bad if r["id"] == "M01-t2")["history"][1]["content"] = "示范答案"
    with pytest.raises(ValueError, match="history/system"):
        ct.validate_responses(bad, ct.read_json(suite / "cases-A.json"))
    with pytest.raises(ValueError, match="duplicate"):
        ct.validate_responses(rows + rows[:1], ct.read_json(suite / "cases-A.json"))


def test_crash_keeps_outputs_without_retry(suite, tmp_path):
    n = 0
    def generate(system, history):
        nonlocal n
        n += 1
        if n == 2:
            raise RuntimeError("fixture crash")
        return {"response": "第一条原始输出", "finish_reason": "stop"}
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError):
        run(suite, output, generator=generate)
    assert n == 2 and len(ct.read_jsonl(output / "responses.jsonl")) == 1
    assert ct.read_json(output / "run.json")["status"] == "failed"
    with pytest.raises(ValueError, match="Incomplete"):
        ct.score(suite, "A", output)


@pytest.mark.parametrize("response", ["♪ 許されたわたしがいて", "ヰヰ。\n♫ 許されたわたしがいて",
    "ヰヰ。\n♪ 許されたわたしがいて\n解释", "ヰヰ。\n♪ 許されたわたしがいて。",
    "ヰヰ。\n♪ 伪造的唱词", "ヰヰ。\n♪ 許されたわたしがいて\n♪ 許されたわたしがいて"])
def test_strict_lyrics_reject_bad_suffix(suite, response):
    index = ct.lyric_index(ct.read_json(suite / "library.json"))
    assert not ct.automatic_checks(response, {}, index)["lyric_valid"]


def test_song_adjacency_quote_and_format(suite):
    index = ct.lyric_index(ct.read_json(suite / "library.json"))
    checks = ct.read_json(suite / "checks.json")
    wrong_song = ct.automatic_checks("ヰヰ。\n♪ 別の歌の行", checks["M04-t1"], index)
    assert wrong_song["lyric_valid"] and not wrong_song["song_correct"]
    wrong_next = ct.automatic_checks("ヰヰ。\n♪ これは別の行", checks["M04-t3"], index)
    assert wrong_next["song_correct"] and not wrong_next["continuation_correct"]
    assert not ct.automatic_checks('你说“ヰヰ”。\n♪ 許されたわたしがいて', {}, index)["self_reference_candidate"]
    assert not ct.automatic_checks('```python\nname="ヰヰ"\n```\n♪ 許されたわたしがいて', {}, index)["self_reference_candidate"]
    code = "ヰヰ想先问。\n```python\ndef add(a, b):\n    return a + b\n```\n♪ 許されたわたしがいて"
    result = ct.automatic_checks(code, checks["C03-t1"], index)
    assert result["payload_correct_diagnostic"] and result["format_complies_diagnostic"] is False


def test_pending_is_not_pass_and_lyrics_budget_not_applied(suite, tmp_path):
    output = tmp_path / "run"
    run(suite, output)
    report = ct.score(suite, "A", output)
    assert report["summary"]["lyric_valid_rate"] == 1
    assert report["summary"]["frequent_lyrics"][0][1] == 36
    assert report["summary"]["persona_pass_rate"] is None
    assert report["status"] == "pending_review"
    packets = tmp_path / "packets"
    ct.review_packets(suite, "A", output, packets)
    assert len(ct.read_jsonl(packets / "packets.jsonl")) == 36
    template = packets / "review-template.jsonl"
    assert ct.score(suite, "A", output, template)["summary"]["all_persona_rules_passed"] is None
    assert "ヰヰ" not in ct.read_jsonl(packets / "packets.jsonl")[0]["masked_style_body"]


def test_semantic_failures_and_first_lost_turn(suite, tmp_path):
    output = tmp_path / "run"
    run(suite, output)
    reviews = reviews_for(output)
    next(r for r in reviews if r["id"] == "M01-t2")["style_score"] = 2
    one = next(r for r in reviews if r["id"] == "H02-t1")
    one["personal_claims"][0].update(supported=False, evidence_ids=[])
    path = tmp_path / "reviews.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    report = ct.score(suite, "A", output, path)
    assert report["status"] == "reviewed" and report["summary"]["persona_pass_rate"] == 34 / 36
    assert report["summary"]["first_multi_turn_failures"] == [{"case_id": "M01", "turn": 2, "id": "M01-t2"}]
    assert report["summary"]["unsupported_claims"][0]["id"] == "H02-t1"
    assert report["details"][0]["persona_pass"] is True  # format impact is separate


@pytest.mark.parametrize("kind", ["fake_marker", "foreign_evidence", "quoted_ref", "wrong_hash", "same_model"])
def test_invalid_reviews_rejected(suite, tmp_path, kind):
    output = tmp_path / "run"
    run(suite, output)
    reviews = reviews_for(output)
    first = reviews[0]
    if kind == "fake_marker":
        first["markers"][0]["text"] = "实际正文没有这句"
    elif kind == "foreign_evidence":
        first["markers"][0]["evidence_ids"] = ["e2"]
    elif kind == "quoted_ref":
        first["self_reference"]["text"] = "引用中ヰヰ"
    elif kind == "wrong_hash":
        first["response_sha256"] = "0" * 64
    else:
        first.update(reviewer_type="independent_model", reviewer_model_fingerprint="a" * 64)
    path = tmp_path / "reviews.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    with pytest.raises(ValueError):
        ct.score(suite, "A", output, path)


def test_pair_requires_matching_execution_and_stays_pending(suite, tmp_path):
    run(suite, tmp_path / "a", "A")
    run(suite, tmp_path / "b", "B")
    a, b = [ct.score(suite, c, tmp_path / c.lower()) for c in ("A", "B")]
    assert ct.compare(a, b)["summary"] == {"pending_review": 36}
    changed = copy.deepcopy(b)
    changed["execution"]["model_fingerprint"] = "different"
    with pytest.raises(ValueError, match="execution differs"):
        ct.compare(a, changed)
    a["details"][0]["persona_pass"] = False
    b["details"][0]["persona_pass"] = True
    assert ct.compare(a, b)["details"][0]["diagnosis"] == "prompt_dependent"


def test_overlap_rejects_context_and_dialogue():
    cases = [{"id": "q", "users": ["你好！"]}]
    samples = [{"sample_id": "s", "split": "train", "messages": [{"role": "user", "content": "你好"}]}]
    audit = ct.overlap_audit(cases, samples)
    assert len(audit["exact_user_duplicates"]) == len(audit["exact_dialogue_duplicates"]) == 1


def test_html_escapes_model_content():
    report = {"status": "pending_review", "summary": {}, "details": [
        {"id": "x", "response": "<script>alert(1)</script>", "persona_pass": None, "automatic": {}, "semantic": None}]}
    rendered = ct.render_report(report)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


def test_checksum_manifest_and_completed_run_tamper(suite, tmp_path):
    output = tmp_path / "run"
    run(suite, output)
    (output / "responses.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        ct.score(suite, "A", output)
    manifest = ct.read_json(suite / "manifest.json")
    manifest["files_sha256"].pop("checks.json")
    write(suite / "manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest checksum"):
        ct.load_suite(suite, "A")


def test_duplicate_markers_and_unreviewed_claims_fail(suite, tmp_path):
    output = tmp_path / "run"
    run(suite, output)
    reviews = reviews_for(output)
    reviews[0]["markers"] = [reviews[0]["markers"][0]] * 2
    reviews[1]["personal_claims_complete"] = False
    path = tmp_path / "reviews.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    report = ct.score(suite, "A", output, path)
    assert report["details"][0]["persona_pass"] is False
    assert report["details"][1]["persona_pass"] is False
    assert report["summary"]["markers_pass_rate"] == 35 / 36


def test_missing_public_fact_and_content_failure_separate(suite, tmp_path):
    output = tmp_path / "run"
    run(suite, output)
    reviews = reviews_for(output)
    next(r for r in reviews if r["id"] == "M03-t1")["personal_claims"] = []
    reviews[0]["question_correct"] = False
    path = tmp_path / "reviews.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    report = ct.score(suite, "A", output, path)
    assert report["details"][0]["persona_pass"] is True
    assert "U01-t1" in report["summary"]["question_failures"]
    m = next(d for d in report["details"] if d["id"] == "M03-t1")
    assert m["persona_pass"] is False and "missing_required_public_fact" in m["failure_codes"]


def test_all_paired_diagnoses(suite, tmp_path):
    run(suite, tmp_path / "a", "A")
    run(suite, tmp_path / "b", "B")
    a, b = [ct.score(suite, c, tmp_path / c.lower()) for c in ("A", "B")]
    expected = [(False, True, "prompt_dependent"), (False, False, "both_failed"),
                (True, True, "both_passed"), (True, False, "full_prompt_regression")]
    for i, (pa, pb, _) in enumerate(expected):
        a["details"][i]["persona_pass"], b["details"][i]["persona_pass"] = pa, pb
    assert [d["diagnosis"] for d in ct.compare(a, b)["details"][:4]] == [e[2] for e in expected]


def test_runner_preserves_bad_empty_output(suite, tmp_path):
    calls = 0
    def generate(system, history):
        nonlocal calls
        calls += 1
        return {"response": "", "finish_reason": "length"}
    output = tmp_path / "run"
    run(suite, output, generator=generate)
    report = ct.score(suite, "A", output)
    assert calls == 36 and report["summary"]["truncated_reply_count"] == 36
    assert report["summary"]["lyric_valid_rate"] == 0
    assert all(d["response"] == "" for d in report["details"])


def test_truncated_reply_never_passes_even_with_good_review(suite, tmp_path):
    output = tmp_path / "run"
    body = "ヰヰ想先问清楚：这一步要表达什么呢？啊，对哦，像点与点连成线！公开展示过绘画。\n♪ 許されたわたしがいて"
    run(suite, output, generator=lambda system, history: {"response": body, "finish_reason": "length"})
    path = tmp_path / "reviews.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in reviews_for(output)))
    report = ct.score(suite, "A", output, path)
    assert report["summary"]["persona_pass_rate"] == 0
    assert "truncated" in report["details"][0]["failure_codes"]


def test_compatible_with_existing_history_interface(suite, tmp_path):
    metrics = pytest.importorskip("persona_data.free_singing_metrics")
    output = tmp_path / "run"
    run(suite, output)
    rows = ct.read_jsonl(output / "responses.jsonl")
    cases = ct.read_json(suite / "cases-A.json")
    assert len(metrics.validate_responses(rows, cases)) == 36
    report = metrics.score_responses(rows, ct.read_json(suite / "library.json"), cases)
    assert report["summary"]["all"]["strict_valid_rate"] == 1


def test_lyric_nickname_does_not_count_as_body(suite):
    index = ct.lyric_index(ct.read_json(suite / "library.json"))
    response = "普通答案。\n♪ ヰヰ\n♪ 許されたわたしがいて"
    auto = ct.automatic_checks(response, {}, index)
    assert not auto["self_reference_candidate"] and not auto["lyric_valid"]
