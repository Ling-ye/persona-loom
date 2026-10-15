import json

import pytest
from typer.testing import CliRunner

from persona_data.cli import app
from persona_data.free_singing_metrics import LyricCatalog
from persona_data.recognizable_lyrics_metrics import RecognizableLyricCatalog, score_files, score_responses


def library():
    return {"songs": [
        {"work_id": "window", "title": "夜风", "version_id": "v1",
         "full_text": "我把窗边的小灯留给晚归的风\n沿着那条蓝色小路走到天明"},
        {"work_id": "paper", "title": "纸上颜色", "version_id": "v2",
         "full_text": "把未曾说出的颜色留在纸上\n我把窗边的小灯留给晚归的风"},
    ]}


@pytest.mark.parametrize("response", [
    "♪ 我把窗边的小灯留给晚归的风\n然后我们继续聊天吧。",
    "我想唱：我把窗边的小灯留给晚归的风",
    "今天想到那句‘我把窗边的小灯留给晚归的风’，很适合这里。",
    "我把窗边的小灯留给晚归的风",
])
def test_lyrics_anywhere_without_marker_or_fixed_ending(response):
    result = RecognizableLyricCatalog(library()).assess(response)
    assert result["recognizable_lyric_present"]
    assert result["source_song_candidates"] == ["paper", "window"]
    assert result["segments"][0]["evidence"][0]["version_id"] == "v1"


def test_adaptation_and_splicing_allowed_without_changing_historical_exact_rule():
    index = RecognizableLyricCatalog(library())
    for response in ["♪ 我把窗边的小灯留给迟归的风", "♪ 把窗边的小灯留给晚归的风",
                     "♪ 把窗边的小灯留给晚归的风，把未曾说出的颜色留在纸上"]:
        assert index.assess(response)["recognizable_lyric_present"]
        assert not LyricCatalog(library()).assess(response)["strict_valid"]


def test_short_whole_originals_pass_and_a_real_title_chorus_can_be_sung():
    corpus = {"songs": [{"work_id": "a", "title": "回家", "version_id": "va",
                         "full_text": "回家\n还有你\n遠い明日へ"}]}
    exact = LyricCatalog(corpus)
    revised = RecognizableLyricCatalog(corpus)
    for original in corpus["songs"][0]["full_text"].splitlines():
        response = "♪ " + original
        assert exact.assess(response)["strict_valid"]
        assert revised.assess(response)["recognizable_lyric_present"]
    assert not revised.assess("我听了《回家》。")["recognizable_lyric_present"]
    assert revised.assess("遠い明日へ")["recognizable_lyric_present"]


@pytest.mark.parametrize("response", ["♪", "我今天听了《夜风》和《纸上颜色》。", "♪ 夜风", "我最喜欢夜风"])
def test_marker_and_title_not_enough(response):
    assert not RecognizableLyricCatalog(library()).assess(response)["recognizable_lyric_present"]


def test_translation_is_pending_not_a_fabrication_verdict():
    result = RecognizableLyricCatalog(library()).assess("♪ A lantern waits by my window for the late wind")
    assert result["local_status"] == "pending_semantic_review"
    assert not result["recognizable_lyric_present"]
    assert result["needs_semantic_review"]


def test_unrelated_singing_does_not_auto_pass():
    result = RecognizableLyricCatalog(library()).assess("♪ 太阳变成会做饭的宇宙飞船")
    assert result["lyric_like_expression_present"]
    assert not result["recognizable_lyric_present"]


def test_tiny_shared_words_do_not_prove_song_relation():
    assert not RecognizableLyricCatalog(library()).assess("♪ 窗边，颜色，晚归的风")['recognizable_lyric_present']


def test_long_unrelated_song_not_authenticated_by_one_short_fragment():
    response = "♪ 我把窗边的小灯留给晚归的风，" + "宇宙飞船开始在大海上种蘑菇" * 4
    assert not RecognizableLyricCatalog(library()).assess(response)["recognizable_lyric_present"]


def test_presence_only_one_linked_lyric_is_enough_and_shared_songs_not_unique():
    result = RecognizableLyricCatalog(library()).assess("♪ 太空飞船烤蘑菇\n♪ 我把窗边的小灯留给晚归的风")
    assert result["recognizable_lyric_present"]
    assert len(result["source_song_candidates"]) == 2


def rows():
    return [{"id": "a-t1", "case_id": "a", "turn": 1, "system": "", "finish_reason": "stop",
             "history": [{"role": "user", "content": "晚上好"}],
             "response": "♪ 我把窗边的小灯留给迟归的风"}]


def cases():
    return [{"id": "a", "users": ["晚上好"], "system": ""}]


def test_all_replies_denominator_and_pending_separate():
    data = rows()
    data.append({"id": "b-t1", "case_id": "b", "turn": 1, "system": "",
                 "history": [{"role": "user", "content": "问好"}], "response": "♪ 原创宇宙飞船"})
    prompts = cases() + [{"id": "b", "users": ["问好"], "system": ""}]
    result = score_responses(data, library(), prompts)
    assert result["summary"]["local_recognition_rate"] == 0.5
    assert result["summary"]["pending_semantic_review"] == 1
    assert not result["summary"]["automatic_release_eligible"]


def test_history_and_source_schema_checked():
    data = rows()
    data[0]["history"] = [{"role": "user", "content": "另一个问题"}]
    with pytest.raises(ValueError, match="history"):
        score_responses(data, library(), cases())
    with pytest.raises(ValueError, match="full_text"):
        RecognizableLyricCatalog({"songs": [{"work_id": "a", "title": "只有元数据"}]})


def test_cli_idempotent_and_does_not_overwrite_old_scores_or_inputs(tmp_path):
    response_path, library_path, case_path = [tmp_path / x for x in ("rows.jsonl", "library.json", "cases.json")]
    response_path.write_text(json.dumps(rows()[0], ensure_ascii=False) + "\n", encoding="utf-8")
    library_path.write_text(json.dumps(library(), ensure_ascii=False), encoding="utf-8")
    case_path.write_text(json.dumps(cases(), ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "score.json"
    runner = CliRunner()
    args = ["benchmark", "lyrics-recognizable", "--responses", str(response_path),
            "--library", str(library_path), "--cases", str(case_path), "--output", str(output)]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    original = output.read_bytes()
    assert runner.invoke(app, args).exit_code == 0
    assert output.read_bytes() == original
    output.write_text('{"old":true}')
    with pytest.raises(ValueError, match="Existing score"):
        score_files(response_path, library_path, case_path, output)
    assert output.read_text() == '{"old":true}'
    with pytest.raises(ValueError, match="overwrite"):
        score_files(response_path, library_path, case_path, response_path)
