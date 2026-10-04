import pytest

from persona_data.lyric_eval import score_responses


def test_score_requires_exact_final_lyrics_without_repair():
    library = {"lines": [{"text":"原创测试歌词甲","split":"train"},
                          {"text":"原创测试歌词乙","split":"test"}]}
    responses = [{"id":"a","response":"这是一条自然回答。\n♪ 原创测试歌词甲"},
                 {"id":"b","response":"这是一条自然回答。\n♪ 原创测试歌词乙\n后面又补了说明"},
                 {"id":"c","response":"这是一条自然回答。\n♪ 编造的歌词"},
                 {"id":"d","response":"这是一条自然回答。\n♪ 原创测试歌词乙"}]
    report = score_responses(responses, library, ["a","b","c","d"])
    assert report["singing_suffix_rate"] == .75
    assert report["exact_supplied_lyric_rate"] == .5
    assert report["exact_training_lyric_rate"] == .25
    assert report["context_quality"] == "requires_human_review"
    assert responses[1]["response"].endswith("后面又补了说明")


def test_benchmark_cannot_hide_failed_or_duplicate_responses():
    library = {"lines":[]}
    with pytest.raises(ValueError,match="Missing"):
        score_responses([{"id":"one","response":""}],library,["one","two"])
    with pytest.raises(ValueError,match="unique"):
        score_responses([{"id":"one","response":""},{"id":"one","response":""}],library)
