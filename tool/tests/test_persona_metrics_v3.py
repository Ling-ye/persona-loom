import pytest

from persona_data.persona_metrics_v3 import (
    LyricIndex,
    blind_pair_packets,
    body_diagnostics,
    clustered_paired_bootstrap,
    score_responses,
)


@pytest.fixture
def library():
    return {"lines": [
        {"id": "a", "text": "原创测试歌句，风从山间来", "title": "原创甲", "url": "https://example.test/a", "version_id": "v1"},
        {"id": "b", "text": "把这朵小花放在窗边吧", "title": "原创乙", "url": "https://example.test/b", "version_id": "v2"},
    ]}


def test_exact_quote_requires_entire_line_and_retains_provenance(library):
    index = LyricIndex(library, ["原创测试歌句，风从山间来"])
    result = index.match("原创测试歌句，风从山间来")
    assert result["strict_full_match"] and result["seen_training_full_match"]
    assert result["provenance"][0]["id"] == "a"
    assert not index.match("原创测试歌句，风从海边来")["normalized_full_match"]
    assert not index.match("把这朵小花放在窗边吧 原创测试歌句风从山间来")["normalized_full_match"]


def test_typographic_normalization_never_fuzzy_repairs_words(library):
    index = LyricIndex(library)
    result = index.match("「原创测试歌句 风从山间来！」")
    assert result["normalized_full_match"] and not result["strict_full_match"]
    assert not index.match("原创测试歌词风从山间来")["normalized_full_match"]
    assert not index.match("")["normalized_full_match"]


def test_fragment_only_does_not_count_as_verified_lyric(library):
    index = LyricIndex(library)
    result = index.match("这朵小花放在窗边吧")
    assert result["contiguous_fragment_only"]
    assert not result["normalized_full_match"]
    assert not index.match("小花")["contiguous_fragment_only"]


def test_marker_format_is_distinct_from_real_citation(library):
    inputs = [
        {"id": "1", "response": "♪ 我乱写的原创测试歌词"},
        {"id": "2", "response": "收到啦。\n原创测试歌句，风从山间来"},
        {"id": "3", "response": "收到啦。\n♪ 原创测试歌句，风从山间来"},
        {"id": "4", "response": "收到啦。\n♪ 原创测试歌句，风从山间来\n额外的话"},
    ]
    report = score_responses(inputs, library)
    assert report["summary"]["all"]["singing_suffix_rate"] == .5
    assert report["summary"]["all"]["normalized_full_match_rate"] == .5
    assert report["summary"]["all"]["exact_cited_singing_suffix_rate"] == .25
    assert inputs[3]["response"].endswith("额外的话")


def test_valid_lyric_does_not_imply_seen_during_training(library):
    report = score_responses([{"id": "1", "response": "♪ 把这朵小花放在窗边吧"}], library,
                             ["原创测试歌句，风从山间来"])
    assert report["details"][0]["unseen_library_full_match"]
    assert not report["details"][0]["seen_training_full_match"]


def test_duplicate_missing_and_mislabeled_turns_fail_closed(library):
    row = {"id": "c-t1", "case_id": "c", "turn": 1, "response": "好。"}
    case = {"id": "c", "users": ["一个问题", "第二个问题"]}
    with pytest.raises(ValueError, match="unique"):
        score_responses([row, row], library)
    with pytest.raises(ValueError, match="Missing"):
        score_responses([row], library, cases=[case])
    with pytest.raises(ValueError, match="case_id or turn"):
        score_responses([{**row, "turn": 2}], library, cases=[{**case, "users": ["一个问题"]}])


def test_history_audit_rejects_gold_answer_substitution(library):
    cases = [{"id": "c", "users": ["记住青色", "是什么颜色"],
              "turn_checks": {"2": {"required_alias_groups": [["青色", "青绿"]]}}}]
    rows = [
        {"id": "c-t1", "case_id": "c", "turn": 1, "response": "记住了。", "history": [{"role": "user", "content": "记住青色"}]},
        {"id": "c-t2", "case_id": "c", "turn": 2, "response": "青色。\n♪ 把这朵小花放在窗边吧", "finish_reason": "length",
         "history": [{"role": "user", "content": "记住青色"}, {"role": "assistant", "content": "完美参考答案"}, {"role": "user", "content": "是什么颜色"}]},
    ]
    report = score_responses(rows, library, cases=cases)
    assert report["conversations"][0]["history_mismatch_ids"] == ["c-t2"]
    assert report["summary"]["untruncated"]["count"] == 1
    assert report["details"][1]["lexical_check"]["required_alias_group_matches"] == [True]


def test_lyric_does_not_satisfy_memory_check(library):
    cases = [{"id": "c", "users": ["哪里？"], "turn_checks": {"1": {"required_alias_groups": [["窗边"]]}}}]
    report = score_responses([{"id": "c-t1", "case_id": "c", "turn": 1, "response": "不知道。\n♪ 把这朵小花放在窗边吧"}], library, cases=cases)
    assert report["details"][0]["lexical_check"]["required_alias_group_matches"] == [False]


def test_template_concentration_and_duplicates_are_diagnostics():
    report = body_diagnostics(["啊，这样就好。", "啊，这样就好！", "我来试试。"])
    assert report["starts_with_ah_rate"] == pytest.approx(2 / 3)
    assert report["normalized_duplicate_excess"] == 1
    assert "authenticity" in report["interpretation"]


def test_cluster_bootstrap_is_paired_and_deterministic():
    a = [{"id": "a1", "score": 2}, {"id": "a2", "score": 4}, {"id": "b1", "score": 1}]
    b = [{**row, "score": row["score"] + 1} for row in a]
    mapping = {"a1": "a", "a2": "a", "b1": "b"}
    result = clustered_paired_bootstrap(a, b, mapping, ["score"], repetitions=100)
    assert result["conversation_count"] == 2
    assert result["fields"]["score"] == {"mean_delta": 1, "ci95": [1, 1]}
    assert result == clustered_paired_bootstrap(a, b, mapping, ["score"], repetitions=100)
    with pytest.raises(ValueError, match="identical"):
        clustered_paired_bootstrap(a, b[:-1], mapping, ["score"])


def test_blind_packets_strip_run_labels_and_keep_divergent_histories():
    cases = [{"id": "c", "users": ["你好"], "knowledge_coverage": "not_applicable"}]
    a = [{"id": "c-t1", "case_id": "c", "turn": 1, "response": "左", "run": "secret_left", "history": []}]
    b = [{**a[0], "response": "右", "run": "secret_right", "history": [{"role": "user", "content": "你好"}]}]
    packets, mapping = blind_pair_packets(a, b, cases)
    assert "secret" not in str(packets)
    assert packets["packets"][0]["A"]["history"] != packets["packets"][0]["B"]["history"]
    assert set(mapping["mapping"]["c-t1"].values()) == {"left", "right"}


def test_pair_sides_are_balanced_not_merely_random():
    cases = [{"id": f"c{i}", "users": ["你好"]} for i in range(10)]
    left = [{"id": f"c{i}-t1", "case_id": f"c{i}", "turn": 1, "response": "左"} for i in range(10)]
    right = [{**r, "response": "右"} for r in left]
    _, mapping = blind_pair_packets(left, right, cases)
    assert sum(m["A"] == "left" for m in mapping["mapping"].values()) == 5
