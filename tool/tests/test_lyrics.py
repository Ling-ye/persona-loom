import json
from collections import Counter
from pathlib import Path

import pytest

from persona_data.lyric_pilot import LyricReply, LyricSample, assemble, read_lyric_recipe
from persona_data.lyrics import check_capacity, extract_lines, import_lyrics, make_library
from persona_data.models import AdapterError, Character, Config, Source, digest
from persona_data.store import Store


def fixture_config(tmp_path, character="original"):
    return Config(character=Character(id=character, name="原创测试歌手"),
                  sources=[Source(id="user_lyrics", channel="local", adapter="local_import",
                                  usages=[], options={"content_type": "lyrics"})],
                  workspace=str(tmp_path / "workspace"))


def lyric_file(tmp_path, name="原创歌曲"):
    folder = tmp_path / "incoming"
    folder.mkdir(exist_ok=True)
    path = folder / (name + "_test_202610041200.txt")
    # Original test-only lyric, unrelated to the real artist corpus.
    path.write_bytes("窓辺のランプに小さな朝が来る\r\n  紙の船から手を振ってみよう  \r\n".encode())
    return folder, path


def test_import_keeps_raw_bytes_and_does_not_infer_lyricist(tmp_path):
    config = fixture_config(tmp_path)
    folder, path = lyric_file(tmp_path)
    report = import_lyrics(config, folder)
    assert report["songs"] == 1 and report["downloaded_by_agent"] == 0
    store = Store(config.workspace)
    record = store.selected_documents(config)[0]
    assert record["document"]["author"] is None
    assert record["document"]["metadata"]["credit_status"] == "not_supplied"
    assert (Path(config.workspace) / record["raw_path"]).read_bytes() == path.read_bytes()
    assert record["document"]["metadata"]["original_sha256"] == digest(path.read_bytes())
    assert "\r" not in record["document"]["text"]
    store.close()


def test_repeat_import_is_idempotent_but_changed_text_is_new_version(tmp_path):
    config = fixture_config(tmp_path)
    folder, path = lyric_file(tmp_path)
    first = import_lyrics(config, folder)["versions"][0]["version_id"]
    assert import_lyrics(config, folder)["versions"][0]["version_id"] == first
    path.write_text(path.read_text() + "\n時計の鳥が帰り道を知らせる", encoding="utf-8")
    assert import_lyrics(config, folder)["versions"][0]["version_id"] != first
    store = Store(config.workspace)
    assert store.db.execute("select count(*) from documents").fetchone()[0] == 1
    assert store.db.execute("select count(*) from versions").fetchone()[0] == 2
    assert len(store.selected_documents(config)) == 1
    store.close()


def test_disabled_sources_and_characters_are_isolated(tmp_path):
    config = fixture_config(tmp_path)
    folder, _ = lyric_file(tmp_path)
    import_lyrics(config, folder)
    config.sources[0].enabled = False
    with pytest.raises(AdapterError, match="enabled"):
        import_lyrics(config, folder)
    store = Store(config.workspace)
    with pytest.raises(AdapterError, match="three"):
        make_library(config, store)
    other = fixture_config(tmp_path, "another")
    assert store.selected_documents(other) == []
    store.close()


def test_reject_html_without_partial_database_import(tmp_path):
    config = fixture_config(tmp_path)
    folder, _ = lyric_file(tmp_path)
    (folder / "wrong.txt").write_text("<html>Sign in</html>")
    with pytest.raises(AdapterError, match="HTML"):
        import_lyrics(config, folder)
    assert not (Path(config.workspace) / "corpus.sqlite").exists()


def test_song_catalog_does_not_count_as_lyrics(tmp_path):
    with pytest.raises(AdapterError, match="No TXT"):
        import_lyrics(fixture_config(tmp_path), tmp_path)
    with pytest.raises(AdapterError, match="capacity"):
        check_capacity({"lines": []}, [{"split": "train", "messages": [{"role": "assistant"}]}])


def test_offsets_repetition_and_unclosed_quotes():
    text = "短い\n  窓辺のランプに小さな朝が来る  \n\n窓辺のランプに小さな朝が来る\n「まだ終わらない歌の\n"
    lines = extract_lines(text, "version", "原创测试", "file:///original")
    assert len(lines) == 1
    line = lines[0]
    assert line["line_number"] == 2
    assert text[line["start"]:line["end"]] == line["text"]


def test_identical_refrains_cannot_cross_song_splits(tmp_path):
    config = fixture_config(tmp_path)
    folder, _ = lyric_file(tmp_path)
    for n in range(1, 12):
        # Different full songs, with a shared single short refrain.
        text = f"共通の小さな朝が来る\n{n}番の窓辺を過ぎる紙の鳥\n" + (chr(0x3042 + n) * 30 + "\n") * 8
        (folder / f"原创歌曲{n}.txt").write_text(text, encoding="utf-8")
    import_lyrics(config, folder)
    store = Store(config.workspace)
    library = make_library(config, store)
    assert library["cross_split_identical_lines_excluded"] > 0
    split_keys = {split: {r["text_key"] for r in library["lines"] if r["split"] == split}
                  for split in ("train", "validation", "test")}
    assert not split_keys["train"] & split_keys["validation"]
    assert not split_keys["train"] & split_keys["test"]
    store.close()


def assembly_fixture():
    recipe = {"system_prompt": "原创角色测试。", "max_body_chars": 120,
              "lyrics": {"required": True, "max_line_uses": 5, "suffix": "\n♪ "}}
    base = {"number": 1, "split": "train", "messages": [
        {"role": "system", "content": "old"}, {"role": "user", "content": "今天折好了一只纸船。"},
        {"role": "assistant", "content": "旧回答。"}]}
    line = {"id": "line", "split": "train", "text": "紙の船から手を振ってみよう", "text_key": "text"}
    candidate = LyricSample(number=1, replies=[
        LyricReply(body="哇，小船做好啦，仿佛马上就要出发了。", line_id="line", connection="纸船对应话题。")])
    return recipe, base, line, candidate


def test_each_reply_gets_exact_final_lyric_and_user_is_unchanged():
    recipe, base, line, candidate = assembly_fixture()
    messages, refs, errors = assemble(candidate, base, {"line": line}, recipe, Counter())
    assert not errors
    assert messages[1] == base["messages"][1]
    assert messages[-1]["content"].endswith("\n♪ " + line["text"])
    assert messages[-1]["content"].count("♪") == 1
    assert refs[0]["connection"] == "纸船对应话题。"


def test_missing_foreign_and_overused_lyrics_fail_closed():
    recipe, base, line, candidate = assembly_fixture()
    assert "missing_lyric" in assemble(candidate, base, {}, recipe, Counter())[2]
    assert "foreign_or_cross_split_lyric" in assemble(
        candidate, base, {"line": line | {"split": "test"}}, recipe, Counter())[2]
    assert "lyric_overused" in assemble(candidate, base, {"line": line}, recipe, Counter(text=5))[2]


def test_multi_turn_requires_a_lyric_for_each_reply():
    recipe, base, line, candidate = assembly_fixture()
    base["messages"] += [{"role": "user", "content": "它已经浮在水上啦。"},
                         {"role": "assistant", "content": "原来的第二轮。"}]
    assert "wrong_turn_count_or_number" in assemble(candidate, base, {"line": line}, recipe, Counter())[2]
    candidate.replies.append(candidate.replies[0])
    assert "same_lyric_twice_in_conversation" in assemble(candidate, base, {"line": line}, recipe, Counter())[2]


def test_recipe_never_falls_back_to_body_only(tmp_path):
    import yaml
    path = Path(__file__).parents[1] / "configs/isekaijoucho-review-v4.yaml"
    recipe = yaml.safe_load(path.read_text())
    recipe["lyrics"]["required"] = False
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="every assistant"):
        read_lyric_recipe(bad)


def test_changed_dataset_invalidates_loading_report(tmp_path):
    from persona_data.lyric_pilot import export_lyric_review
    config = fixture_config(tmp_path)
    recipe, base, line, candidate = assembly_fixture()
    line.update(version_id="v1", title="原创测试", url="file:///original", line_number=1)
    messages, refs, _ = assemble(candidate, base, {"line": line}, recipe, Counter())
    store = Store(config.workspace)
    store.save_build("test", config.character.id, {}, 100)
    payload = candidate.model_dump() | {"messages": messages, "lyrics": refs, "topic": "daily",
                                       "fact_evidence_ids": [], "shared_style_evidence_ids": []}
    store.save_sample("test", "train", payload, {"reason": "原创测试"}, True, 50)
    root, report = export_lyric_review(config, store, "test", recipe, {"songs": [line]}, [base])
    validation = root / "dataset/llamafactory_validation.json"
    validation.write_text(json.dumps({"passed": True, "files": report["files"]}))
    payload = payload | {"number": 2}
    store.save_sample("test", "train", payload, {"reason": "原创测试"}, True, 50)
    export_lyric_review(config, store, "test", recipe, {"songs": [line]}, [base, base | {"number": 2}])
    assert json.loads(validation.read_text())["status"] == "stale"
    assert not json.loads(validation.read_text())["passed"]
    store.close()
