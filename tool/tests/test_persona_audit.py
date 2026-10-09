import copy
import json

import pytest

from persona_data.persona_audit import (
    audit_dataset,
    duplicate_audit,
    evidence_audit,
    heldout_visibility,
    lyric_statistics,
    normalize,
    read_evidence_database,
    split_reply,
    style_statistics,
)


def row(sample="a", split="train", answer="啊，桌子湿了。\n♪ 架空の練習歌", **extra):
    return {"id": sample, "split": split, "topic": "daily",
            "messages": [{"role": "user", "content": "我打翻了水。"},
                         {"role": "assistant", "content": answer}], **extra}


def test_lyric_only_final_line():
    assert split_reply("正文\n♪ 架空の練習歌") == ("正文", "架空の練習歌")
    assert split_reply("正文\n♪ 架空の練習歌\n解释")[1] is None
    assert split_reply("正文♪ 架空の練習歌")[1] is None


def test_normalization_and_original_lyric_matching_are_distinct():
    assert normalize("Ａ， b　!") == "ab"
    report = lyric_statistics(["正文\n♪ 空 白"], {"lines": [{"text": "空白"}]}, {"空白"})
    assert report["exact_library_matches"] == 0
    assert report["normalized_library_matches"] == 1
    assert report["exact_training_matches"] == 0


def test_sparse_lyric_counts_per_pass():
    result = lyric_statistics(["x\n♪ aa", "x\n♪ aa", "x\n♪ bb"])
    assert result["line_use_histogram"] == {1: 1, 2: 1}
    assert result["singleton_lines"] == 1
    assert result["exact_library_matches"] is None


def test_style_flags_do_not_count_lyrics():
    data = audit_dataset([row(answer="桌子湿了。\n♪ 啊")])
    assert data["by_split"]["train"]["style"]["markers"]["ah_opening"]["count"] == 0
    assert style_statistics(["啊！", "这样吗？"])["markers"]["question"]["count"] == 1


def test_exact_duplicate_bodies_detected_even_with_different_lyrics():
    report = duplicate_audit([row(), row("b", "test", "啊，桌子湿了。\n♪ 別の架空歌")])
    assert len(report["exact_groups"]) == 2
    assert all(item["cross_split"] for item in report["exact_groups"])


def test_budget_exhaustion_not_pass():
    result = duplicate_audit([row(), row("b", answer="完全不同")], pair_limit=0)
    assert not result["near_check_complete"]


def test_shared_style_is_expected_but_fact_source_leakage_is_visible():
    evidence = {"s": {"version_id": "v", "attribution": "first_person", "kind": "style"}}
    versions = {"v": {"url": "https://example.org/interview", "text": "x"}}
    rows = [row(shared_style_evidence_ids=["s"], fact_evidence_ids=["s"]),
            row("b", "test", shared_style_evidence_ids=["s"], fact_evidence_ids=["s"])]
    report = evidence_audit(rows, evidence, versions, {"splits": {"v": "train"}})
    assert report["summary"]["style"]["shared_style_expected"]
    assert report["summary"]["fact"]["cross_split_versions"]["v"] == ["test", "train"]
    assert [x["code"] for x in report["issues"]] == ["fact_declared_split_mismatch"]


def test_missing_foreign_and_non_person_style_reported():
    evidence = {"e": {"version_id": "v", "attribution": "staff", "character": "other"}}
    result = evidence_audit([row(shared_style_evidence_ids=["e", "missing"])], evidence,
                            {"v": {"url": "https://example.org", "text": "x"}}, character="wanted")
    assert {x["code"] for x in result["issues"]} == {
        "foreign_character_evidence", "style_not_first_person", "missing_evidence"}


def test_export_mismatch_and_lyric_corruption():
    data = [row(lyrics=[{"text": "different"}])]
    report = audit_dataset(data, exported_splits={"train": []})
    assert {x["code"] for x in report["integrity"]["issues"]} == {"export_mismatch", "lyric_provenance_mismatch"}


def test_audit_never_mutates_inputs():
    data = [row()]
    before = copy.deepcopy(data)
    audit_dataset(data)
    assert data == before


def test_unseen_fact_visibility_does_not_assert_absent_knowledge():
    data = [row(), row("b", "test", fact_evidence_ids=["f"])]
    result = heldout_visibility(data, {"f": {"meaning": "《架空曲》由某人作词"}})
    fact = result["samples"][0]["facts"][0]
    assert not fact["reference_seen_in_training"]
    assert fact["title_literal_probes"] == [{"term": "架空曲", "present": False}]
    assert "alternative" in result["note"]


def test_duplicate_ids_fail():
    with pytest.raises(ValueError, match="Duplicate sample"):
        audit_dataset([row(), row()])
    with pytest.raises(ValueError, match="Duplicate response"):
        audit_dataset([row()], response_runs={"r": [{"id": "a"}, {"id": "a"}]})


def test_database_character_filter_and_read_only(tmp_path):
    import sqlite3
    path = tmp_path / "test.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("CREATE TABLE evidence(id,character,version_id,kind,payload);"
                         "CREATE TABLE documents(id,character); CREATE TABLE versions(id,document_id,payload);")
        for name in ("one", "two"):
            db.execute("INSERT INTO documents VALUES(?,?)", (name, name))
            db.execute("INSERT INTO versions VALUES(?,?,?)", (name, name, json.dumps({"url": "https://example.org"})))
            db.execute("INSERT INTO evidence VALUES(?,?,?,?,?)", (name, name, name, "style", "{}"))
    before = path.read_bytes()
    evidence, versions = read_evidence_database(path, "one")
    assert set(evidence) == set(versions) == {"one"}
    assert path.read_bytes() == before
