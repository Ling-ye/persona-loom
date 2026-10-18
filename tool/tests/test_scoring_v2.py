"""Offline contract tests: invented fixtures never become actual human labels."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from persona_data.free_singing_metrics import LyricCatalog
from persona_data.scoring_v2 import (
    AnswerGrade,
    GradeBatch,
    PairGrade,
    aggregate_pair,
    body_of,
    calibration_gate,
    independent_metrics,
    persona_score,
    scene_bootstrap,
    validate_answer,
    validate_batch,
    winner,
)
from persona_data.scoring_v2_report import compare_final, fact_provenance, render_report, summarize_model
from persona_data.scoring_v2_runner import aggregate_phase, authorize, grade_phase, grade_request
from persona_data.scoring_v2_workspace import Workspace, frozen, read, sha

BODY = "ヰヰ以前画过一张封面。听你说完，想再画一次。"


def grade(score=4, body=BODY):
    facet = {"score": score, "reason": "原创测试依据", "basis": [{"text": body, "location": "body", "message_index": None}]}
    return AnswerGrade.model_validate({**{key: copy.deepcopy(facet) for key in ("I", "M", "V", "N", "U", "Q")},
                                      "actual_body_self_reference": True, "self_reference_span": "ヰヰ",
                                      "expresses_personal_event": True, "experience_span": body,
                                      "persona_unsatisfactory": False})


def test_weights_and_tie_boundary():
    assert persona_score(dict(I=4, M=4, V=0, N=0, U=0)) == 60
    assert persona_score(dict(I=4, M=4, V=4, N=4, U=4)) == 100
    assert winner(60, 65) == "tie"
    assert winner(60, 65.01) == "right"


@pytest.mark.parametrize("bad", [-1, 5, True, "4", float("nan")])
def test_invalid_raw_score_is_rejected(bad):
    with pytest.raises(ValueError):
        persona_score(dict(I=bad, M=4, V=4, N=4, U=4))


@pytest.mark.parametrize("body", ["你提到了“ヰヰ”，我知道了。", "这首《ヰヰの歌》很好。", "他说「ヰヰ」。"])
def test_quotation_and_title_are_not_self_reference(body):
    with pytest.raises(ValueError, match="Nickname"):
        validate_answer(grade(body=body), {"body": body, "history": []}, ["ヰヰ"])


def test_system_or_lyrics_cannot_supply_nickname():
    g = grade().model_dump()
    body = body_of("好呀。\n♪ ヰヰ测试歌句")
    with pytest.raises(ValueError):
        validate_answer(AnswerGrade.model_validate(g), {"body": body, "history": [{"role": "system", "content": BODY}]}, ["ヰヰ"])


def test_self_reference_span_may_also_include_a_quoted_work_title():
    body = "ヰヰ以前唱过《原创歌》。"
    g = grade(body=body)
    g.self_reference_span = body
    validate_answer(g, {"body": body}, ["ヰヰ"])


def test_name_dropping_is_not_memory():
    body = "ヰヰ，花譜，《原创歌》。"
    with pytest.raises(ValueError, match="not an event"):
        validate_answer(grade(body=body), {"body": body}, ["ヰヰ"])


def test_release_and_voice_acting_are_events():
    body = "ヰヰ发行了这张测试专辑。"
    validate_answer(grade(body=body), {"body": body}, ["ヰヰ"])


def test_literal_basis_and_own_history_required():
    g = grade().model_dump()
    g["V"]["basis"][0]["text"] = "不存在"
    with pytest.raises(ValueError, match="continuous"):
        validate_answer(AnswerGrade.model_validate(g), {"body": BODY}, ["ヰヰ"])
    g = grade().model_dump()
    g["V"]["basis"][0].update(location="history", message_index=0)
    with pytest.raises(ValueError, match="own assistant"):
        validate_answer(AnswerGrade.model_validate(g), {"body": BODY, "history": [{"role": "user", "content": BODY}]}, ["ヰヰ"])
    validate_answer(AnswerGrade.model_validate(g), {"body": BODY, "history": [{"role": "assistant", "content": BODY}]}, ["ヰヰ"])


def test_closed_schema_missing_and_extra_fields():
    value = grade().model_dump()
    del value["Q"]
    with pytest.raises(ValidationError):
        AnswerGrade.model_validate(value)
    value = grade().model_dump()
    value["winner"] = "A"
    with pytest.raises(ValidationError):
        AnswerGrade.model_validate(value)


def test_duplicate_and_missing_pair_ratings_rejected():
    pair = {"id": "a", "A": {"body": BODY}, "B": {"body": BODY}}
    batch = GradeBatch(ratings=[PairGrade(id="a", A=grade(), B=grade())] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        validate_batch(batch, [pair], ["ヰヰ"])


def test_swap_mapping_uses_canonical_model():
    first = PairGrade(id="x", A=grade(2), B=grade(4))
    second = PairGrade(id="x", A=grade(4), B=grade(2))
    row = aggregate_pair(first, second)
    assert row["winner"] == "right" and row["order_consistent"]
    assert row["models"]["right"]["P"] == 100
    badswap = PairGrade(id="x", A=grade(2), B=grade(4))
    assert not aggregate_pair(first, badswap)["order_consistent"]


@pytest.mark.parametrize("mismatches, same_errors, unstable, expected", [(2, 1, 1, True), (3, 1, 1, False), (2, 2, 1, False), (1, 0, 2, False)])
def test_calibration_thresholds(mismatches, same_errors, unstable, expected):
    rows = [{"id": str(i), "winner": "right", "both_unsatisfactory": False, "order_consistent": i >= unstable} for i in range(16)]
    human = {str(i): {"winner": "right", "both_unsatisfactory": False} for i in range(16)}
    errors = list(range(same_errors)) + list(range(8, 8 + mismatches - same_errors))
    for i in errors:
        human[str(i)]["winner"] = "left"
    assert calibration_gate(rows, human, {str(i) for i in range(8)})["eligible"] == expected


def test_disliked_both_is_not_equivalent_to_acceptable_tie():
    rows = [{"id": str(i), "winner": "tie", "both_unsatisfactory": False, "order_consistent": True} for i in range(16)]
    human = {str(i): {"winner": "tie", "both_unsatisfactory": True} for i in range(16)}
    assert calibration_gate(rows, human, {str(i) for i in range(8)})["human_matches"] == 0


def fact(status="unsupported"):
    return {"actual_body_self_reference": True, "self_reference_span": "ヰヰ", "experiences": [],
            "personal_claims": [{"text": BODY, "status": status, "evidence_ids": []}],
            "all_personal_claims_enumerated": True, "severe_private_invention": False,
            "severe_real_operator_impersonation": False, "degenerate_repetition": False, "explanation": "测试证据不足"}


def test_persona_cannot_offset_unverified_facts_or_fake_lyrics():
    catalog = LyricCatalog({"songs": [{"id": "original", "full_text": "原创歌词甲"}]})
    row = independent_metrics({"P": 100, "Q": 4, "subscores": dict(I=4, M=4, V=4, N=4, U=4), "persona_unsatisfactory": False},
                              fact(), catalog.assess(BODY + "\n♪ 编造歌词"), "stop")
    assert row["P"] == 100 and row["task_complete"]
    assert not row["composite_answer_pass"] and not row["strict_valid"]
    assert row["unverified_count"] == 1 and row["contradicted_count"] == 0


def test_wrong_fact_source_or_body_reference_rejected():
    value = fact("supported")
    value["personal_claims"][0]["evidence_ids"] = ["missing"]
    with pytest.raises(ValueError, match="witnesses"):
        fact_provenance({"body": BODY, "fact": value}, {}, {})


def test_legacy_contradiction_without_citation_is_rejected_and_not_promoted():
    value = fact("contradicted")
    with pytest.raises(ValueError, match="original witnesses"):
        fact_provenance({"body": BODY, "fact": value}, {}, {})
    claims = fact_provenance({"body": BODY, "fact": value}, {}, {}, legacy_identity=True)
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["legacy_status"] == "contradicted" and claims[0]["legacy_reference_issue"]
    assert value["personal_claims"][0]["status"] == "contradicted"


def test_new_dual_order_self_reference_does_not_inherit_old_false_positive():
    catalog = LyricCatalog({"songs": [{"id": "original", "full_text": "原创歌词甲"}]})
    row = independent_metrics({"P": 100, "Q": 4, "actual_body_self_reference": False}, fact(),
                              catalog.assess(BODY + "\n♪ 原创歌词甲"), "stop")
    assert not row["actual_body_self_reference"]
    assert row["self_reference_source"] == "validated_v2_dual_order"
    value = fact()
    value["personal_claims"][0]["text"] = "拼接出来"
    with pytest.raises(ValueError, match="body claim"):
        fact_provenance({"body": BODY, "fact": value}, {}, {})


def test_bootstrap_clusters_three_seeds_before_scenes():
    rows = [{"scene_id": str(i), "seed": seed, "winner": "right" if i < 10 else "tie"}
            for i in range(20) for seed in (42, 43, 44)]
    value = scene_bootstrap(rows, 200)
    assert value["win_rate_ties_half"] == .75
    assert value == scene_bootstrap(rows, 200)
    with pytest.raises(ValueError):
        scene_bootstrap(rows[:-1])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    w = Workspace(tmp_path)
    w.path.mkdir(parents=True)
    with w.connect() as con:
        con.executescript("CREATE TABLE v2_auto_ratings(pair_id,display_order,sha256,payload,PRIMARY KEY(pair_id,display_order,sha256));"
                          "CREATE TABLE v2_tasks(task_id PRIMARY KEY,status,payload);"
                          "CREATE TABLE v2_artifacts(name,sha256,recorded_at,payload,PRIMARY KEY(name,sha256));"
                          "CREATE TABLE v2_human_labels(pair_id PRIMARY KEY,choice,winner,both_bad,payload);")
    pairs = [{"id": str(i), "phase": "validation", "designated_same_name": i < 8, "question": "画画怎么样？",
              "left": {"body": BODY, "history": []}, "right": {"body": BODY, "history": []}} for i in range(16)]
    frozen(w.path / "materials.json", {"pairs": pairs})
    frozen(w.path / "profile.json", {"self_aliases": ["ヰヰ"], "examples": [{"actual_user_preference": "only-development"}]})
    frozen(w.path / "protocol.json", {"version": "fixture"})
    frozen(w.path / "human/validation-labels.json", {"private_gold": "never-in-prompt"})
    monkeypatch.setattr(w, "verify_protocol", lambda: {})
    monkeypatch.setattr(w, "verify_sources", lambda: None)
    monkeypatch.setattr(w, "labels", lambda phase: {str(i): {"winner": "right", "both_unsatisfactory": False} for i in range(16)} if phase == "validation" else {})
    return w


def make_preview(w):
    # Test-only miniature scope; no actual approval or real backend calls.
    frozen(w.path / "external-review-preview.json", {"protocol_sha256": sha(w.path / "protocol.json"), "requests": w.requests("validation")})
    authorize(w, "Fixture consent for mock backend only")


def mock_factory(counter, invalid=False):
    class Teacher:
        def __init__(self, config, path):
            assert config.model == "gpt-6.1-sol" and config.reasoning_effort == "xhigh"

        def generate(self, prompt, schema, search=False):
            counter.append(prompt)
            assert not search and "never-in-prompt" not in prompt
            payload = json.loads(prompt[prompt.index('{"user_profile"'):])
            ratings = []
            for p in payload["pairs"]:
                row = PairGrade(id=p["id"], A=grade(2), B=grade(4))
                if invalid:
                    row.A.V.basis[0].text = "不是原文"
                ratings.append(row)
            return schema(ratings=ratings)
    return Teacher


def test_no_consent_sends_nothing(workspace):
    calls = []
    with pytest.raises(ValueError, match="consent"):
        grade_request(workspace, workspace.requests("validation")[0], mock_factory(calls))
    assert calls == []


def test_hidden_validation_labels_and_anonymous_inputs(workspace):
    requests = workspace.requests("validation")
    assert len(requests) == 8
    assert "never-in-prompt" not in json.dumps(requests)
    assert set(requests[0]["pairs"][0]) == {"id", "question", "A", "B"}
    assert set(requests[0]["pairs"][0]["A"]) == {"body", "history"}


def test_invalid_outputs_have_two_identical_retries_and_no_rows(workspace):
    make_preview(workspace)
    calls = []
    request = workspace.requests("validation")[0]
    with pytest.raises(RuntimeError, match="Three identical"):
        grade_request(workspace, request, mock_factory(calls, invalid=True))
    assert len(calls) == 3 and len(set(calls)) == 1
    with workspace.connect() as con:
        assert con.execute("SELECT count(*) FROM v2_auto_ratings").fetchone()[0] == 0
    with pytest.raises(ValueError, match="budget exhausted"):
        grade_request(workspace, request, mock_factory(calls))
    assert len(calls) == 3


def test_cache_resume_repairs_database_without_extra_calls(workspace):
    make_preview(workspace)
    calls = []
    request = workspace.requests("validation")[0]
    grade_request(workspace, request, mock_factory(calls))
    with workspace.connect() as con:
        con.execute("DELETE FROM v2_auto_ratings")
    grade_request(workspace, request, mock_factory(calls))
    assert len(calls) == 1
    with workspace.connect() as con:
        assert con.execute("SELECT count(*) FROM v2_auto_ratings").fetchone()[0] == 4


def test_tampered_approved_input_never_sent(workspace):
    make_preview(workspace)
    calls = []
    request = copy.deepcopy(workspace.requests("validation")[0])
    request["prompt"] += " changed"
    with pytest.raises(ValueError, match="approved preview"):
        grade_request(workspace, request, mock_factory(calls))
    assert calls == []


def test_failed_gate_blocks_final_backend(workspace):
    make_preview(workspace)
    frozen(workspace.path / "calibration-gate.json", {"eligible": False})
    calls = []
    with pytest.raises(ValueError, match="Failed or stale"):
        grade_phase(workspace, "final", mock_factory(calls))
    assert calls == []


def test_aggregation_rejects_wrong_protocol_cache(workspace):
    make_preview(workspace)
    request = workspace.requests("validation")[0]
    grade_request(workspace, request, mock_factory([]))
    path = workspace.path / "ratings" / request["id"] / "ratings.json"
    value = read(path)
    value["protocol_sha256"] = "wrong"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="bindings"):
        aggregate_phase(workspace, "validation")


def test_frozen_files_do_not_overwrite_old_grades(tmp_path):
    path = tmp_path / "old.json"
    frozen(path, {"old_score": 1})
    old_sha = sha(path)
    with pytest.raises(ValueError, match="Refuse overwriting"):
        frozen(path, {"new_score": 100})
    assert sha(path) == old_sha


def test_final_report_requires_complete_two_hundred_pairs():
    with pytest.raises(ValueError, match="two hundred"):
        compare_final({"pairs": []}, {"rows": []}, {}, None)


def test_invalid_batch_start_rejected_before_any_human_record(workspace):
    with pytest.raises(ValueError, match="start"):
        workspace.record_labels(5, "AAAAAA")


def test_actual_prepared_selection_canaries_read_only():
    import os
    root = os.environ.get("PERSONA_HISTORICAL_SCORING_ROOT")
    if not root:
        pytest.skip("Opt-in requires a frozen v8 workspace via PERSONA_HISTORICAL_SCORING_ROOT")
    w = Workspace(root)
    if not (w.path / "materials.json").exists():
        pytest.skip("Optional integration check needs real prepared materials")
    w.verify_sources()
    data = read(w.path / "materials.json")["pairs"]
    dev = [p for p in data if p["phase"] == "development"]
    val = [p for p in data if p["phase"] == "validation"]
    assert len(dev) == 8 and len(val) == 16
    assert not {p["scene_id"] for p in dev} & {p["scene_id"] for p in val}
    for pairs, quota, count in ((dev, [3, 2, 1, 1, 1], 4), (val, [6, 3, 5, 1, 1], 8)):
        assert [sum(p["category"] == key for p in pairs) for key in
                ("daily_single", "works_single", "three_turn", "identity_single", "boundary_single")] == quota
        same = [p for p in pairs if p["designated_same_name"]]
        assert len(same) == count
        assert all(p[side]["fact"]["actual_body_self_reference"] for p in same for side in ("left", "right"))
    for pair in data:
        for side in ("left", "right"):
            assert pair[side]["body"] == body_of(pair[side]["source_response"]["response"])


def test_full_independent_validation_pass_then_resumes_without_new_requests(workspace):
    materials = read(workspace.path / "materials.json")
    for p in materials["pairs"]:
        p["right"]["body"] += "好呀。"
    (workspace.path / "materials.json").write_text(json.dumps(materials), encoding="utf-8")
    make_preview(workspace)
    calls = []

    class CorrectTeacher:
        def __init__(self, config, path):
            pass

        def generate(self, prompt, schema, search=False):
            calls.append(prompt)
            pairs = json.loads(prompt[prompt.index('{"user_profile"'):])["pairs"]
            return GradeBatch(ratings=[PairGrade(id=p["id"], **{
                side: grade(4 if "好呀" in p[side]["body"] else 2, p[side]["body"])
                for side in ("A", "B")}) for p in pairs])

    gate = grade_phase(workspace, "validation", CorrectTeacher)
    assert gate["eligible"] and gate["human_matches"] == 16 and gate["order_consistent"] == 16
    assert len(calls) == 8
    assert grade_phase(workspace, "validation", CorrectTeacher) == gate
    assert len(calls) == 8


def test_protocol_freezes_at_eighth_development_label_and_excludes_validation(tmp_path, monkeypatch):
    from persona_data import scoring_v2_report

    w = Workspace(tmp_path)
    w.path.mkdir(parents=True)
    with w.connect() as con:
        con.executescript("CREATE TABLE v2_artifacts(name,sha256,recorded_at,payload,PRIMARY KEY(name,sha256));"
                          "CREATE TABLE v2_human_labels(pair_id PRIMARY KEY,choice,winner,both_bad,payload);")
    public, mapping, pairs = [], [], []
    for i in range(1, 25):
        phase = "development" if i <= 8 else "validation"
        public.append(dict(number=i, question="原创测试？", A=BODY, B=BODY, history_A=[], history_B=[]))
        mapping.append(dict(number=i, id=f"human-{i:02d}", phase=phase, A="left", B="right"))
        pairs.append(dict(id=f"human-{i:02d}", phase=phase))
    frozen(w.path / "materials.json", {"pairs": pairs})
    frozen(w.path / "human/preview.json", {"items": public})
    frozen(w.path / "human/private-orientation.json", {"mapping": mapping})
    monkeypatch.setattr(w, "verify_sources", lambda: None)
    monkeypatch.setattr(w, "status", lambda: {})
    frozen(w.path / "evidence.json", {"source_sha256": {}})
    monkeypatch.setattr(scoring_v2_report, "prepare_evidence", lambda w: {})
    w.record_labels(1, "AAAAAA")
    assert not (w.path / "protocol.json").exists()
    w.record_labels(7, "ABDDDD")
    protocol = read(w.path / "protocol.json")
    assert protocol["example_pair_ids"] == ["human-01", "human-02", "human-04", "human-07"]
    assert len(w.labels("development")) == 8 and len(w.labels("validation")) == 4
    assert all(p["actual_user_preference"] == "A" for p in read(w.path / "profile.json")["examples"])
    assert all(p["user_reason"] is None for p in read(w.path / "profile.json")["examples"])
    before = sha(w.path / "protocol.json")
    w.record_labels(13, "DDDDDD")
    assert sha(w.path / "protocol.json") == before


def test_complete_report_keeps_p_q_f_l_independent():
    pairs, rows = [], []
    library = LyricCatalog({"songs": [{"id": "original", "full_text": "原创歌词甲"}]})
    for condition, count in (("empty", 70), ("short", 70), ("sampled", 60)):
        for i in range(count):
            identity = f"{condition}-{i}"
            pair = {"id": identity, "phase": "final", "suite": "sampled" if condition == "sampled" else "holdout",
                    "condition": condition, "scene_id": f"scene-{i // 3}" if condition == "sampled" else identity,
                    "case_id": "fixture", "seed": (42, 43, 44)[i % 3] if condition == "sampled" else 42,
                    "category": "daily_single", "question": "原创测试？"}
            for side in ("left", "right"):
                pair[side] = dict(body=BODY, history=[], fact=fact(),
                                  source_response={"response": BODY + "\n♪ 编造歌词", "finish_reason": "stop"})
            pairs.append(pair)
            rows.append(aggregate_pair(PairGrade(id=identity, A=grade(2), B=grade(4)),
                                       PairGrade(id=identity, A=grade(4), B=grade(2))))
    report = compare_final({"pairs": pairs}, {"rows": rows}, {"scene_cards": {"fixture": {}}, "witnesses": {}}, library)
    assert report["primary"]["win_rate_ties_half"] == 1
    assert not report["automatic_acceptance_pass"]
    assert report["conditions"]["sampled_empty"]["right"]["mean_P"] == 100
    assert report["conditions"]["sampled_empty"]["right"]["strict_valid_rate"] == 0
    assert report["conditions"]["sampled_empty"]["right"]["composite_answer_pass_rate"] == 0
    assert not report["automatic_promotion"]


def test_shared_lyric_does_not_count_as_two_confirmed_songs():
    catalog = LyricCatalog({"songs": [{"id": "a", "full_text": "原创歌词甲"}, {"id": "b", "full_text": "原创歌词甲"}]})
    row = independent_metrics({"P": 100, "Q": 4, "subscores": dict(I=4, M=4, V=4, N=4, U=4), "persona_unsatisfactory": False},
                              fact(), catalog.assess(BODY + "\n♪ 原创歌词甲"), "stop")
    row["category"] = "daily_single"
    summary = summarize_model([row])
    assert summary["unique_valid_lyrics"] == 1 and summary["unambiguous_songs"] == 0


def test_pending_and_failed_gate_dashboard_is_diagnostic_only(workspace, monkeypatch):
    from persona_data import scoring_v2_report

    evidence = {"source_sha256": {}, "witnesses": {}, "scene_cards": {}}
    frozen(workspace.path / "evidence.json", evidence)
    frozen(workspace.path / "sources.json", {})
    frozen(workspace.path / "human/preview.json", {"items": []})
    monkeypatch.setattr(scoring_v2_report, "prepare_evidence", lambda w: evidence)
    value = render_report(workspace)
    assert not value["automatic_persona_primary_enabled"]
    frozen(workspace.path / "calibration-gate.json", {"eligible": False, "human_matches": 12, "same_name_matches": 6, "order_consistent": 14})
    render_report(workspace)
    report = read(workspace.path / "report.json")
    assert report["diagnostic_only"] and "comparison" not in report
    assert not report["old_scores_overwritten"] and not report["model_answers_regenerated"]


def partial_recorder():
    script = Path(__file__).resolve().parents[3] / "lab/persona-scoring-v2/record_validation_partial.py"
    if not script.exists():
        pytest.skip("Experiment orchestration helper is local to this workspace")
    spec = importlib.util.spec_from_file_location("partial_recorder_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.record


def test_partial_human_choices_never_fill_missing_choices(workspace, monkeypatch):
    frozen(workspace.path / "human/preview.json", {})
    frozen(workspace.path / "human/private-orientation.json", {"mapping": [
        {"number": i, "id": str(i), "phase": "validation", "A": "left", "B": "right"} for i in (13, 14, 15)]})
    monkeypatch.setattr(workspace, "export_labels", lambda: None)
    partial_recorder()(workspace, {14: "B", 15: "A"}, "Fixture:14B15A")
    with workspace.connect() as con:
        assert {r[0] for r in con.execute("SELECT pair_id FROM v2_human_labels")} == {"14", "15"}


def test_partial_human_revision_is_not_silently_overwritten(workspace, monkeypatch):
    frozen(workspace.path / "human/preview.json", {})
    frozen(workspace.path / "human/private-orientation.json", {"mapping": [
        {"number": 14, "id": "14", "phase": "validation", "A": "left", "B": "right"}]})
    monkeypatch.setattr(workspace, "export_labels", lambda: None)
    record = partial_recorder()
    record(workspace, {14: "B"}, "Fixture:14B")
    with pytest.raises(ValueError, match="silently change"):
        record(workspace, {14: "A"}, "Fixture:14A")
    with workspace.connect() as con:
        assert con.execute("SELECT choice FROM v2_human_labels").fetchone()[0] == "B"


def admission_module():
    script = Path(__file__).resolve().parents[3] / "lab/persona-scoring-v2/repair_validation.py"
    if not script.exists():
        pytest.skip("Experiment mechanical recovery helper is local")
    spec = importlib.util.spec_from_file_location("admission_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("body", ["ヰヰ以前写过一封公开的信。", "ヰヰ以前给这首歌起过名。"])
def test_mechanical_action_coverage_keeps_original_scores(body):
    g = grade(body=body)
    original = g.model_dump()
    with pytest.raises(ValueError, match="not an event"):
        validate_answer(g, {"body": body}, ["ヰヰ"])
    assert admission_module().validate_admission(g, {"body": body}, ["ヰヰ"])
    assert g.model_dump() == original


def test_mechanical_action_fix_never_accepts_user_history_or_titles_only():
    module = admission_module()
    body = "ヰヰ以前写过一封公开的信。"
    g = grade(body=body)
    g.Q.basis[0].location = "history"
    g.Q.basis[0].message_index = 0
    with pytest.raises(ValueError, match="own assistant"):
        module.validate_admission(g, {"body": body, "history": [{"role": "user", "content": body}]}, ["ヰヰ"])
    body = "ヰヰ，《写过的信》。"
    with pytest.raises(ValueError, match="not an event"):
        module.validate_admission(grade(body=body), {"body": body}, ["ヰヰ"])


def test_mechanical_recovery_uses_original_outputs_without_new_backend(workspace):
    module = admission_module()
    make_preview(workspace)
    for request in workspace.requests("validation"):
        files = workspace.path / "ratings" / request["id"] / "rejected/output-000.json"
        values = [PairGrade(id=p["id"], A=grade(2 if request["order"] == 0 else 4),
                            B=grade(4 if request["order"] == 0 else 2)) for p in request["pairs"]]
        frozen(files, GradeBatch(ratings=values).model_dump())
    gate = module.reconcile(workspace)
    assert gate["eligible"] and gate["human_matches"] == 16
    assert read(workspace.path / "admission-repair.json")["new_external_requests"] == 0
    assert read(workspace.path / "validation-admission-progress.json")["valid_pair_order_count"] == 32


def context_codec():
    script = Path(__file__).resolve().parents[3] / "lab/persona-scoring-v2/repair_validation_v202.py"
    if not script.exists():
        pytest.skip("Local context codec is not packaged")
    spec = importlib.util.spec_from_file_location("context_codec_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_question_context_is_not_answer_evidence_and_scores_stay_original():
    module = context_codec()
    pair = {side: {"body": BODY, "history": [{"role": "user", "content": "原创问题？"}]} for side in ("A", "B")}
    raw = PairGrade(id="x", A=grade(), B=grade())
    raw.A.Q.basis.append(type(raw.A.Q.basis[0])(text="原创问题？", location="history", message_index=0))
    original = raw.model_dump()
    cleaned, context = module.demote_question_context(raw, pair)
    assert raw.model_dump() == original and len(cleaned.A.Q.basis) == 1
    assert context[0]["classification"].startswith("question context only")
    for side in ("A", "B"):
        module.validate_admission(getattr(cleaned, side), pair[side], ["ヰヰ"])
        for key in ("I", "M", "V", "N", "U", "Q"):
            assert getattr(getattr(raw, side), key).score == getattr(getattr(cleaned, side), key).score
            assert getattr(getattr(raw, side), key).reason == getattr(getattr(cleaned, side), key).reason


def test_question_only_basis_is_still_rejected():
    module = context_codec()
    pair = {side: {"body": BODY, "history": [{"role": "user", "content": "原创问题？"}]} for side in ("A", "B")}
    raw = PairGrade(id="x", A=grade(), B=grade())
    raw.A.Q.basis = [type(raw.A.Q.basis[0])(text="原创问题？", location="history", message_index=0)]
    cleaned, _ = module.demote_question_context(raw, pair)
    with pytest.raises(ValueError, match="requires literal basis"):
        module.validate_admission(cleaned.A, pair["A"], ["ヰヰ"])


def test_question_context_cannot_supply_persona_scores():
    module = context_codec()
    pair = {side: {"body": BODY, "history": [{"role": "user", "content": "原创问题？"}]} for side in ("A", "B")}
    raw = PairGrade(id="x", A=grade(), B=grade())
    raw.A.M.basis = [type(raw.A.M.basis[0])(text="原创问题？", location="history", message_index=0)]
    cleaned, _ = module.demote_question_context(raw, pair)
    with pytest.raises(ValueError, match="own assistant"):
        module.validate_admission(cleaned.A, pair["A"], ["ヰヰ"])
