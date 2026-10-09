import json
import sqlite3
from pathlib import Path

import pytest

from persona_data.experiment_store import ExperimentStore, hash_file, hash_value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def response(number=1):
    return {
        "id": f"case-t{number}",
        "case_id": "case",
        "turn": number,
        "response": f"原创测试回复{number}",
        "history": [],
        "finish_reason": "stop",
    }


def run_fixture(directory, responses=None, completed=True, cap=384):
    directory.mkdir(parents=True, exist_ok=True)
    responses = [response()] if responses is None else responses
    path = directory / "responses.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in responses))
    metadata = {
        "status": "completed" if completed else "running",
        "cases_path": "/not-read/dev_cases.json",
        "cases_sha256": "cases_hash",
        "settings": {"infer_dtype": "bfloat16", "enable_thinking": False},
        "decode": {"max_new_tokens": cap, "do_sample": False, "temperature": 0, "seed": 42},
        "retrieval": False,
        "agent": False,
        "suffix_repair": False,
        "count": len(responses),
        "responses_sha256": hash_file(path),
    }
    write(directory / "run.json", metadata)
    return metadata


def test_idempotent_completed_import_and_protocol_versions(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder)
    protocol = tmp_path / "protocol.json"
    write(protocol, {"version": 3, "decode": 384})
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        p1 = store.import_protocol(protocol)
        identity = store.import_inference(folder, p1)
        assert store.import_inference(folder, p1) == identity
        write(protocol, {"version": 3, "decode": 768})
        p2 = store.import_protocol(protocol)
        assert p1 != p2
        assert store.integrity()["counts"]["responses"] == 1
        assert store.integrity()["counts"]["protocols"] == 2
        assert store.integrity()["foreign_key_errors"] == []
        assert (
            store.db.execute("SELECT COUNT(*) FROM import_events WHERE entity_type='inference'").fetchone()[0]
            == 1
        )


def test_incomplete_appends_then_finalizes_and_rejects_completed_changes(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder, completed=False)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        identity = store.import_inference(folder)
        run_fixture(folder, [response(), response(2)], completed=True)
        store.import_inference(folder)
        assert store.integrity()["counts"]["responses"] == 2
        metadata = json.loads((folder / "run.json").read_text())
        metadata["extra_claim"] = "changing history"
        write(folder / "run.json", metadata)
        with pytest.raises(ValueError, match="immutable"):
            store.import_inference(folder)
        saved = store.db.execute(
            "SELECT metadata FROM inference_runs WHERE run_id=?", (identity,)
        ).fetchone()[0]
        assert "extra_claim" not in saved


def test_partial_tail_is_not_fabricated_as_a_complete_response(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder, completed=False)
    with (folder / "responses.jsonl").open("a") as stream:
        stream.write('{"id": "unfinished')
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        row = store.db.execute("SELECT * FROM inference_runs").fetchone()
        assert row["partial_tail"] == 1 and row["response_count"] == 1


def test_previous_rows_cannot_disappear_change_or_reorder(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder, [response(), response(2)], completed=False)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        run_fixture(folder, [response(2), response()], completed=False)
        with pytest.raises(ValueError, match="order changed"):
            store.import_inference(folder)
        run_fixture(folder, [response()], completed=False)
        with pytest.raises(ValueError, match="lost previously"):
            store.import_inference(folder)
        run_fixture(folder, [{**response(), "response": "changed"}, response(2)], completed=False)
        with pytest.raises(ValueError, match="content changed"):
            store.import_inference(folder)
        assert store.integrity()["counts"]["responses"] == 2


def test_completed_file_hash_and_count_are_checked(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder)
    with (folder / "responses.jsonl").open("a") as stream:
        stream.write("\n")
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        with pytest.raises(ValueError, match="checksum"):
            store.import_inference(folder)
        assert store.integrity()["counts"]["inference_runs"] == 0


def test_metrics_must_match_responses_and_are_immutable(tmp_path):
    folder = tmp_path / "run"
    run_fixture(folder)
    metric = folder / "metrics.json"
    value = {
        "metric_version": "3",
        "input_sha256": hash_value([response()]),
        "summary": {"all": {"count": 1}},
    }
    write(metric, value)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        identity = store.import_inference(folder)
        store.import_metrics(identity, metric)
        store.import_metrics(identity, metric)
        write(metric, {**value, "summary": {"all": {"count": 99}}})
        with pytest.raises(ValueError, match="immutable|count"):
            store.import_metrics(identity, metric)
        other = folder / "wrong.json"
        write(other, {**value, "input_sha256": "wrong"})
        with pytest.raises(ValueError, match="bind"):
            store.import_metrics(identity, other)
        assert store.integrity()["counts"]["metrics"] == 1


def judge_fixture(directory, left, right, completed=True):
    directory.mkdir()
    binding = {
        "inputs": {
            side: {"path": str(folder / "responses.jsonl"), "sha256": hash_file(folder / "responses.jsonl")}
            for side, folder in (("left", left), ("right", right))
        },
        "mock": False,
        "model": "example-judge",
    }
    ratings = [
        {
            "id": "case-t1",
            "conversation_fit": 3,
            "persona_fit": 2,
            "grounding": 4,
            "lyric_context": 0,
            "reason": "Original fixture reason",
            "claims": [],
        }
    ]
    result = {
        "binding_sha256": hash_value(binding),
        "mock": False,
        "count": 1,
        "scale": "0..4, no weighted total",
        "left": ratings,
        "right": ratings,
        "means": {},
    }
    write(directory / "result.json", result)
    manifest = {"binding": binding, "status": "completed" if completed else "running"}
    if completed:
        manifest["result_sha256"] = hash_file(directory / "result.json")
    write(directory / "manifest.json", manifest)
    return manifest, result


def test_paired_scores_preserve_scale_bindings_and_pending_status(tmp_path):
    left, right, judge = tmp_path / "left", tmp_path / "right", tmp_path / "judge"
    run_fixture(left)
    run_fixture(right)
    manifest, _result = judge_fixture(judge, left, right, completed=False)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(left)
        store.import_inference(right)
        store.import_judge(judge)
        assert store.integrity()["counts"]["judge_ratings"] == 0
        manifest.update(status="completed", result_sha256=hash_file(judge / "result.json"))
        write(judge / "manifest.json", manifest)
        store.import_judge(judge)
        store.import_judge(judge)
        assert store.integrity()["counts"]["judge_ratings"] == 2
        row = store.db.execute("SELECT scale,mock FROM paired_judges").fetchone()
        assert row[0] == "0..4, no weighted total" and row[1] == 0
        assert store.integrity()["foreign_key_errors"] == []


def test_judge_missing_response_and_mock_mismatch_fail_without_partial_writes(tmp_path):
    left, right, judge = tmp_path / "left", tmp_path / "right", tmp_path / "judge"
    run_fixture(left)
    run_fixture(right)
    manifest, result = judge_fixture(judge, left, right)
    result["left"][0]["id"] = "invented"
    write(judge / "result.json", result)
    manifest["result_sha256"] = hash_file(judge / "result.json")
    write(judge / "manifest.json", manifest)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(left)
        store.import_inference(right)
        with pytest.raises(ValueError, match="exactly once"):
            store.import_judge(judge)
        assert store.integrity()["counts"]["paired_judges"] == 0


def test_training_identity_adapter_link_and_completed_immutability(tmp_path):
    path = tmp_path / "training-example.json"
    record = {
        "status": "running",
        "config": {"output_dir": "/example/adapter"},
        "inputs": {"parent_adapter": {"sha256": "parent"}},
        "versions": {},
        "preflight": False,
    }
    write(path, record)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        identity = store.import_training(path)
        record.update(
            status="completed", adapter_sha256="trained", model_selection={"basis": "validation_loss"}
        )
        write(path, record)
        store.import_training(path)
        row = store.db.execute("SELECT * FROM training_runs WHERE training_id=?", (identity,)).fetchone()
        assert row["parent_adapter_sha256"] == "parent" and row["adapter_sha256"] == "trained"
        record["model_selection"] = {"basis": "changed_later"}
        write(path, record)
        with pytest.raises(ValueError, match="immutable"):
            store.import_training(path)


def test_grouping_never_mixes_token_caps_or_sampling_settings(tmp_path):
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        for name, cap in (("a", 384), ("b", 768)):
            run_fixture(tmp_path / name, cap=cap)
            store.import_inference(tmp_path / name)
        hashes = [row[0] for row in store.db.execute("SELECT conditions_sha256 FROM inference_runs")]
        assert len(set(hashes)) == 2


def test_other_database_is_refused_without_mutation(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE legacy_results(id INTEGER)")
    before = hash_file(path)
    with pytest.raises(ValueError, match="another application's"):
        ExperimentStore(path)
    assert hash_file(path) == before


def test_selection_requires_explicit_reason(tmp_path):
    path = tmp_path / "selection.json"
    write(path, {"basis": "validation_loss", "reason": "", "adapter_sha256": "adapter"})
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        with pytest.raises(ValueError, match="explicit"):
            store.import_selection(path)
        assert store.integrity()["counts"]["selections"] == 0






def test_default_snapshot_never_returns_previously_imported_sealed_content(tmp_path):
    folder = tmp_path / "sealed-run"
    metadata = run_fixture(folder, [{**response(), "response": "SECRET_SEALED_CONTENT"}])
    metadata["cases_path"] = "/not-read/sealed_cases.json"
    write(folder / "run.json", metadata)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        public = store.snapshot(include_sealed=False)
        assert public["inference_runs"] == [] and public["responses"] == []
        assert "SECRET_SEALED_CONTENT" not in str(public)
        assert len(store.snapshot(include_sealed=True)["responses"]) == 1




def fact_fixture(directory, folders, completed=True):
    directory.mkdir(parents=True, exist_ok=True)
    binding = {
        "model": "example-fact-judge",
        "effort": "high",
        "cases": {"path": "/not-read/dev_fact_cases.json", "sha256": "cases"},
        "cards": {"sha256": "source_cards"},
        "runs": {
            folder.name: {
                "directory": str(folder),
                "run_sha256": hash_file(folder / "run.json"),
                "responses_sha256": hash_file(folder / "responses.jsonl"),
                "metadata": json.loads((folder / "run.json").read_text()),
            }
            for folder in folders
        },
    }
    rating = {
        "judgment_key": "shared-key",
        "verdict": "unknown",
        "claims": [],
        "slots": [],
        "refusal": "honest_unknown_task_unanswered",
        "reason": "Evidence is insufficient.",
    }
    records = [
        {
            "run": folder.name,
            "response_id": response()["id"],
            "judgment_key": "shared-key",
            "raw_response_sha256": hash_value(response()),
            "rating": dict(rating),
        }
        for folder in folders
    ]
    result = {
        "binding_sha256": hash_value(binding),
        "responses": len(records),
        "unique_judgments": 1,
        "records": records,
        "summary_by_run": {},
        "errata": [{"note": "A reading applies only to the short name."}],
    }
    write(directory / "result.json", result)
    manifest = {"binding": binding, "status": "completed" if completed else "running"}
    if completed:
        manifest["result_sha256"] = hash_file(directory / "result.json")
    write(directory / "manifest.json", manifest)
    return manifest, result


def test_fact_pending_completion_cache_mapping_and_independent_scale(tmp_path):
    folders = [tmp_path / "cap384", tmp_path / "cap768"]
    for folder, cap in zip(folders, (384, 768)):
        run_fixture(folder, cap=cap)
    audit = tmp_path / "facts"
    manifest, _ = fact_fixture(audit, folders, completed=False)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        for folder in folders:
            store.import_inference(folder)
        store.import_fact_audit(audit)
        assert store.integrity()["counts"]["fact_ratings"] == 0
        manifest.update(status="completed", result_sha256=hash_file(audit / "result.json"))
        write(audit / "manifest.json", manifest)
        store.import_fact_audit(audit)
        events = store.db.execute("SELECT COUNT(*) FROM import_events").fetchone()[0]
        store.import_fact_audit(audit)
        assert store.db.execute("SELECT COUNT(*) FROM import_events").fetchone()[0] == events
        assert store.integrity()["counts"]["fact_ratings"] == 2
        assert store.integrity()["counts"]["judge_ratings"] == 0
        assert {r[0] for r in store.db.execute("SELECT verdict FROM fact_ratings")} == {"unknown"}
        assert store.integrity()["foreign_key_errors"] == []
        manifest["new_claim"] = "revised after completion"
        write(audit / "manifest.json", manifest)
        with pytest.raises(ValueError, match="immutable"):
            store.import_fact_audit(audit)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("raw", "raw response hash"),
        ("duplicate", "exactly once"),
        ("cached_conflict", "inconsistent ratings"),
        ("metadata", "metadata differs"),
        ("unique", "unique judgment count"),
        ("binding", "binding mismatch"),
    ],
)
def test_fact_provenance_failures_leave_no_partial_records(tmp_path, mutation, match):
    folders = [tmp_path / "left", tmp_path / "right"]
    for folder in folders:
        run_fixture(folder)
    audit = tmp_path / "facts"
    manifest, result = fact_fixture(audit, folders)
    if mutation == "raw":
        result["records"][0]["raw_response_sha256"] = "wrong"
    elif mutation == "duplicate":
        result["records"].append(result["records"][0])
    elif mutation == "cached_conflict":
        result["records"][1]["rating"]["verdict"] = "contradicted"
    elif mutation == "metadata":
        manifest["binding"]["runs"]["left"]["metadata"]["count"] = 999
    elif mutation == "unique":
        result["unique_judgments"] = 2
    elif mutation == "binding":
        result["binding_sha256"] = "wrong"
    write(audit / "result.json", result)
    manifest["result_sha256"] = hash_file(audit / "result.json")
    write(audit / "manifest.json", manifest)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        for folder in folders:
            store.import_inference(folder)
        with pytest.raises(ValueError, match=match):
            store.import_fact_audit(audit)
        assert store.integrity()["counts"]["fact_audits"] == 0
        assert store.integrity()["counts"]["fact_ratings"] == 0


def test_fact_sealed_audit_excluded_by_default_snapshot(tmp_path):
    folder = tmp_path / "sealed-run"
    metadata = run_fixture(folder)
    metadata["cases_path"] = "/not-read/sealed_fact_cases.json"
    write(folder / "run.json", metadata)
    audit = tmp_path / "facts"
    fact_fixture(audit, [folder])
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        store.import_fact_audit(audit)
        public = store.snapshot(include_sealed=False)
        assert public["fact_audits"] == [] and public["fact_ratings"] == []
        assert len(store.snapshot(include_sealed=True)["fact_ratings"]) == 1




def review_fixture(path, audit, folders):
    result = json.loads((audit / "result.json").read_text())
    raw = result["records"][0]["rating"]
    payload = {
        "reviewer": "Test AI reviewer",
        "reviewer_type": "AI_secondary_review",
        "human_approved": False,
        "result_sha256": hash_file(audit / "result.json"),
        "reviews": [
            {
                "judgment_key": "shared-key",
                "raw_rating_sha256": hash_value(raw),
                "raw_verdict": "unknown",
                "reviewed_verdict": "no_answer",
                "reason": "Original test review reason",
                "applies_to": [{"run": f.name, "response_id": response()["id"]} for f in folders],
            }
        ],
        "summary_by_run": {
            f.name: {
                "responses": 1,
                "raw_verdict_counts": {"unknown": 1},
                "reviewed_verdict_counts": {"no_answer": 1},
                "changed_responses": 1,
            }
            for f in folders
        },
    }
    write(path, payload)
    return payload


def test_fact_secondary_review_is_separate_and_immutable(tmp_path):
    folder, audit = tmp_path / "run", tmp_path / "audit"
    run_fixture(folder)
    fact_fixture(audit, [folder])
    path = audit / "secondary-review.json"
    payload = review_fixture(path, audit, [folder])
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        audit_id = store.import_fact_audit(audit)
        store.import_fact_review(audit_id, path)
        store.import_fact_review(audit_id, path)
        assert store.integrity()["counts"]["fact_reviews"] == 1
        assert store.db.execute("SELECT verdict FROM fact_ratings").fetchone()[0] == "unknown"
        payload["unrelated_change"] = True
        write(path, payload)
        with pytest.raises(ValueError, match="immutable"):
            store.import_fact_review(audit_id, path)


@pytest.mark.parametrize(
    "kind,match",
    [("approval", "human approval"), ("hash", "raw rating"), ("summary", "summary"), ("mapping", "mappings")],
)
def test_fact_review_integrity_before_write(tmp_path, kind, match):
    folder, audit = tmp_path / "run", tmp_path / "audit"
    run_fixture(folder)
    fact_fixture(audit, [folder])
    path = audit / "secondary-review.json"
    payload = review_fixture(path, audit, [folder])
    if kind == "approval":
        payload["human_approved"] = True
    elif kind == "hash":
        payload["reviews"][0]["raw_rating_sha256"] = "wrong"
    elif kind == "summary":
        payload["summary_by_run"]["run"]["responses"] = 2
    elif kind == "mapping":
        payload["reviews"][0]["applies_to"] = []
    write(path, payload)
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.import_inference(folder)
        audit_id = store.import_fact_audit(audit)
        with pytest.raises(ValueError, match=match):
            store.import_fact_review(audit_id, path)
        assert store.integrity()["counts"]["fact_reviews"] == 0
