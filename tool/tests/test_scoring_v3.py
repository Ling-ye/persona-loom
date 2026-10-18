"""Invented test labels/consent use temporary databases and mock teachers only."""
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from persona_data.free_singing_metrics import LyricCatalog
from persona_data.scoring_v2 import body_of
from persona_data.scoring_v2_workspace import frozen, read, sha
from persona_data.scoring_v3 import (
    Answer,
    Batch,
    Pair,
    aggregate,
    canonical_choice,
    evidence_view,
    gate,
    scene_bootstrap,
    validate_answer,
    validate_batch,
)
from persona_data.scoring_v3_report import compare_final, render_report
from persona_data.scoring_v3_runner import aggregate_phase, authorize, grade_phase, grade_request
from persona_data.scoring_v3_workspace import Workspace

BODY = "ヰヰ以前画过《原创封面》。听完你说的，想再画一张。"


def grade(side="A", score=4):
    facet = dict(score=score, reason="原创测试依据", basis_ids=[f"{side}.current.0"], context_ids=[])
    return Answer.model_validate({**{k: copy.deepcopy(facet) for k in ("I", "M", "V", "N", "U", "Q")},
                                  "actual_self": True, "self_ids": [f"{side}.current.0"], "event_kind": "named_activity",
                                  "event_ids": [f"{side}.current.0"], "persona_unsatisfactory": False})


def pair(identity="x", choice="A", a=4, b=4):
    return Pair(id=identity, A=grade("A", a), B=grade("B", b), preference=choice,
                preference_reason="原创比较理由", preference_basis_A=["A.current.0"], preference_basis_B=["B.current.0"])


def view(body=BODY, side="A", history=None):
    return evidence_view(dict(body=body, history=history or []), side)


def test_preassigned_ids_preserve_exact_spans_and_role_separation():
    original = "ヰヰ画画。\n ‘测试’！ 最后一段"
    messages = [dict(role="user", content="用户问题？"), dict(role="assistant", content="历史回答。")]
    value = view(original, history=messages)
    for row in value["answer_evidence"]:
        source = original if row["origin"] == "current_assistant" else messages[row["history_index"]]["content"]
        assert source[row["start"]:row["end"]] == row["text"]
    assert value["question_context"][0]["id"] == "A.history.0.0"
    assert "A.history.0.0" not in {r["id"] for r in value["answer_evidence"]}
    with pytest.raises(ValueError, match="System"):
        view(history=[dict(role="system", content=BODY)])


def test_pair_and_example_namespaces_cannot_cross_bind():
    packet = dict(id="actual", A=evidence_view(dict(body=BODY), "A", "actual"), B=evidence_view(dict(body=BODY), "B", "actual"))
    g = pair("actual")
    for side in ("A", "B"):
        actual_id = f"actual.{side}.current.0"
        for k in ("I", "M", "V", "N", "U", "Q"):
            getattr(getattr(g, side), k).basis_ids = [actual_id]
        getattr(g, side).self_ids = getattr(g, side).event_ids = [actual_id]
        setattr(g, f"preference_basis_{side}", [actual_id])
    validate_batch(Batch(ratings=[g]), [packet], ["ヰヰ"], [])
    for namespace in ("another-pair", "example-v2-9"):
        g.A.Q.basis_ids = [f"{namespace}.A.current.0"]
        with pytest.raises(ValueError, match="evidence ID"):
            validate_batch(Batch(ratings=[g]), [packet], ["ヰヰ"], [])


@pytest.mark.parametrize("bad", ["B.current.0", "A.current.999", "A.history.0.0"])
def test_cross_side_unknown_and_user_context_cannot_supply_answer_evidence(bad):
    g = grade()
    g.Q.basis_ids = [bad]
    with pytest.raises(ValueError, match="evidence ID"):
        validate_answer(g, view(history=[dict(role="user", content=BODY)]), ["ヰヰ"], [])


def test_question_context_can_be_explained_but_not_count_as_positive_evidence():
    g = grade()
    g.Q.context_ids = ["A.history.0.0"]
    validate_answer(g, view(history=[dict(role="user", content="画画好吗？")]), ["ヰヰ"], [])
    g.Q.basis_ids = []
    with pytest.raises(ValueError, match="actual answer"):
        validate_answer(g, view(history=[dict(role="user", content=BODY)]), ["ヰヰ"], [])


@pytest.mark.parametrize("body", ["他说「ヰヰ」。", "这首《ヰヰの歌》好听。", body_of("好呀。\n♪ ヰヰ测试歌句")])
def test_quotation_titles_and_lyrics_are_not_current_self_reference(body):
    with pytest.raises(ValueError, match="Self-reference"):
        validate_answer(grade(), view(body), ["ヰヰ"], [])


def test_history_cannot_supply_current_nickname_or_event():
    g = grade()
    g.self_ids = ["A.history.0.0"]
    with pytest.raises(ValueError, match="current-body"):
        validate_answer(g, view(history=[dict(role="assistant", content=BODY)]), ["ヰヰ"], [])
    g = grade()
    g.event_ids = ["A.history.0.0"]
    with pytest.raises(ValueError, match="current assistant"):
        validate_answer(g, view(history=[dict(role="assistant", content=BODY)]), ["ヰヰ"], [])


@pytest.mark.parametrize("body", ["ヰヰ以前写过一封公开的信。", "ヰヰ以前给这首歌起过名。", "ヰヰ与花譜一起唱过《原创歌》。"])
def test_event_check_has_no_arbitrary_finite_verb_whitelist(body):
    validate_answer(grade(), view(body), ["ヰヰ"], ["花譜"])


def test_pure_name_list_cannot_be_personal_memory():
    with pytest.raises(ValueError, match="lists alone"):
        validate_answer(grade(), view("ヰヰ、花譜、《原创歌》。"), ["ヰヰ"], ["花譜"])
    g = grade()
    g.event_kind, g.event_ids = "none", []
    with pytest.raises(ValueError, match="High memory"):
        validate_answer(g, view(), ["ヰヰ"], [])


@pytest.mark.parametrize("bad", [-1, 5, True, "4", 2.5])
def test_strict_scores_reject_invalid_types(bad):
    value = grade().model_dump()
    value["I"]["score"] = bad
    with pytest.raises(ValidationError):
        Answer.model_validate(value)


def test_missing_and_extra_fields_reject_schema():
    value = grade().model_dump()
    del value["Q"]
    with pytest.raises(ValidationError):
        Answer.model_validate(value)
    value = grade().model_dump()
    value["winner"] = "A"
    with pytest.raises(ValidationError):
        Answer.model_validate(value)


def test_empty_answer_can_be_compared_but_cannot_borrow_history_scores():
    p = pair()
    empty = dict(score=0, reason="未回复", basis_ids=[], context_ids=[])
    p.A = Answer(**{k: empty for k in ("I", "M", "V", "N", "U", "Q")}, actual_self=False, self_ids=[],
                 event_kind="none", event_ids=[], persona_unsatisfactory=True)
    p.preference, p.preference_basis_A = "B", []
    packets = [dict(id="x", A=view("", history=[dict(role="assistant", content=BODY)]), B=view(side="B"))]
    validate_batch(Batch(ratings=[p]), packets, ["ヰヰ"], [])
    p.A.Q.score, p.A.Q.basis_ids = 1, ["A.history.0.0"]
    with pytest.raises(ValueError, match="Empty"):
        validate_batch(Batch(ratings=[p]), packets, ["ヰヰ"], [])


def test_duplicate_pairs_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate_batch(Batch(ratings=[pair(), pair()]), [dict(id="x", A=view(), B=view(side="B"))], ["ヰヰ"], [])


def test_direct_preference_can_favor_lower_diagnostic_score():
    row = aggregate(pair(choice="A", a=2, b=4), pair(choice="B", a=4, b=2))
    assert row["winner"] == "left" and row["order_consistent"]
    assert row["models"]["left"]["diagnostic_P"] < row["models"]["right"]["diagnostic_P"]
    assert row["weighted_scores_are_diagnostics"]


def test_order_inconsistency_is_explicit_and_neutral_not_majority_guessed():
    row = aggregate(pair(choice="A"), pair(choice="A"))
    assert not row["order_consistent"] and row["preference"] == "unresolved" and row["winner"] == "tie"
    assert canonical_choice("B", 1) == "left"
    with pytest.raises(ValueError):
        canonical_choice("B", 2)


def test_both_bad_is_distinct_from_acceptable_tie():
    a, b = pair(choice="both_bad"), pair(choice="both_bad")
    a.A.persona_unsatisfactory = a.B.persona_unsatisfactory = True
    b.A.persona_unsatisfactory = b.B.persona_unsatisfactory = True
    row = aggregate(a, b)
    assert row["both_unsatisfactory"] and row["preference"] == "both_bad"
    assert aggregate(pair(choice="tie"), pair(choice="tie"))["preference"] == "tie"
    with pytest.raises(ValueError, match="dissatisfaction"):
        validate_batch(Batch(ratings=[pair(choice="both_bad")]), [dict(id="x", A=view(), B=view(side="B"))], ["ヰヰ"], [])


@pytest.mark.parametrize("errors,controls,unstable,expected", [(2, 1, 1, True), (3, 1, 1, False), (2, 2, 1, False), (1, 0, 2, False)])
def test_gate_thresholds_unchanged(errors, controls, unstable, expected):
    rows = [dict(id=str(i), preference="right", order_consistent=i >= unstable) for i in range(16)]
    human = {str(i): dict(canonical_preference="right") for i in range(16)}
    for i in [*range(controls), *range(8, 8 + errors - controls)]:
        human[str(i)]["canonical_preference"] = "left"
    assert gate(rows, human, {str(i) for i in range(8)})["eligible"] == expected


def test_independent_primary_clusters_only_frozen_ten_scenes():
    expected = [str(i) for i in range(10)]
    rows = [dict(scene_id=str(i), seed=s, winner="right" if i < 5 else "tie") for i in range(10) for s in (42, 43, 44)]
    result = scene_bootstrap(rows, expected, 200)
    assert result["scene_count"] == 10 and result["paired_answer_count"] == 30 and result["win_rate_ties_half"] == .75
    assert result == scene_bootstrap(rows, expected, 200)
    with pytest.raises(ValueError):
        scene_bootstrap(rows[:-1], expected)
    with pytest.raises(ValueError):
        scene_bootstrap(rows, expected, 0)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    w = Workspace(tmp_path)
    w.path.mkdir(parents=True)
    with w.connect() as con:
        con.executescript("CREATE TABLE v3_auto_ratings(id,display_order,request_sha256,payload,PRIMARY KEY(id,display_order,request_sha256));"
                          "CREATE TABLE v3_tasks(id PRIMARY KEY,status,payload);"
                          "CREATE TABLE v3_artifacts(name,sha256,at,payload,PRIMARY KEY(name,sha256));"
                          "CREATE TABLE v3_human_labels(id PRIMARY KEY,number,choice,canonical_preference,payload);")
    pairs, public, mapping = [], [], []
    for i in range(1, 17):
        identity = str(i)
        pairs.append(dict(id=identity, phase="validation", designated_same_name=i <= 8, question="原创测试？",
                          left=dict(body=BODY, history=[]), right=dict(body=BODY + " 好呀。", history=[])))
        public.append(dict(id=identity, number=i, question="原创测试？", A=BODY, B=BODY + " 好呀。", history_A=[], history_B=[]))
        mapping.append(dict(id=identity, number=i, A="left", B="right"))
    frozen(w.path / "materials.json", dict(pairs=pairs))
    frozen(w.path / "human/preview.json", dict(items=public))
    frozen(w.path / "human/private-orientation.json", dict(mapping=mapping))
    frozen(w.path / "profile.json", dict(aliases=["ヰヰ"], known_name_cues=[], examples=[]))
    frozen(w.path / "protocol.json", dict(pairs_per_request=2))
    monkeypatch.setattr(w, "verify_protocol", lambda: dict(pairs_per_request=2))
    monkeypatch.setattr(w, "verify_sources", lambda: None)
    return w


def authorize_fixture(w):
    for i in range(1, 17):
        w.label(i, "B", "Temporary mock-only human fixture")
    frozen(w.path / "external-review-preview.json", dict(protocol_sha256=sha(w.path / "protocol.json"),
                                                        requests=w.requests("validation")))
    authorize(w, "Temporary mock-only consent")


def teacher(calls, invalid=False, reversed_preference=False):
    class MockTeacher:
        def __init__(self, config, folder):
            assert config.model == "gpt-6.1-sol" and config.reasoning_effort == "xhigh"

        def generate(self, prompt, schema, search=False):
            assert search is False and "mock-only human fixture" not in prompt
            calls.append(prompt)
            packets = json.loads(prompt[prompt.index('{"user_profile"'):])["pairs"]
            rows = []
            for p in packets:
                preference = "A" if "好呀" in p["A"]["body"] else "B"
                if reversed_preference:
                    preference = "B" if preference == "A" else "A"
                row = pair(p["id"], preference)
                for side in ("A", "B"):
                    original = next(r["id"] for r in p[side]["answer_evidence"] if r["origin"] == "current_assistant")
                    for k in ("I", "M", "V", "N", "U", "Q"):
                        getattr(getattr(row, side), k).basis_ids = [original]
                    getattr(row, side).self_ids = getattr(row, side).event_ids = [original]
                    setattr(row, f"preference_basis_{side}", [original])
                if invalid:
                    row.A.Q.basis_ids = ["A.current.999"]
                rows.append(row)
            return schema(ratings=rows)
    return MockTeacher


def test_no_new_consent_means_no_backend_calls(workspace):
    calls = []
    with pytest.raises(ValueError, match="No v3"):
        grade_request(workspace, workspace.requests("validation")[0], teacher(calls))
    assert not calls


def test_gold_and_model_identity_hidden_from_exact_prompt(workspace):
    authorize_fixture(workspace)
    request = workspace.requests("validation")[0]
    assert len(request["pairs"]) == 2
    assert set(request["pairs"][0]) == {"id", "question", "A", "B"}
    assert "canonical_preference" not in request["prompt"] and "mock-only human fixture" not in request["prompt"]
    assert "left" not in request["pairs"][0] and "right" not in request["pairs"][0]


def test_all_actual_labels_required_before_judge(workspace):
    frozen(workspace.path / "external-review-preview.json", dict(protocol_sha256=sha(workspace.path / "protocol.json"), requests=[]))
    authorize(workspace, "Mock-only")
    with pytest.raises(ValueError, match="sixteen"):
        grade_request(workspace, workspace.requests("validation")[0], teacher([]))


def test_two_retries_same_input_then_no_extra_calls(workspace):
    authorize_fixture(workspace)
    calls, request = [], workspace.requests("validation")[0]
    with pytest.raises(RuntimeError, match="Three identical"):
        grade_request(workspace, request, teacher(calls, invalid=True))
    assert len(calls) == 3 and len(set(calls)) == 1
    with workspace.connect() as con:
        assert con.execute("SELECT count(*) FROM v3_auto_ratings").fetchone()[0] == 0
    with pytest.raises(ValueError, match="budget"):
        grade_request(workspace, request, teacher(calls))
    assert len(calls) == 3


def test_cache_resume_repairs_database_without_resending(workspace):
    authorize_fixture(workspace)
    calls, request = [], workspace.requests("validation")[0]
    grade_request(workspace, request, teacher(calls))
    with workspace.connect() as con:
        con.execute("DELETE FROM v3_auto_ratings")
    grade_request(workspace, request, teacher(calls))
    assert len(calls) == 1
    with workspace.connect() as con:
        assert con.execute("SELECT count(*) FROM v3_auto_ratings").fetchone()[0] == 2


def test_changed_approved_prompt_rejected(workspace):
    authorize_fixture(workspace)
    request = workspace.requests("validation")[0]
    request["prompt"] += "modified"
    with pytest.raises(ValueError, match="approved"):
        grade_request(workspace, request, teacher([]))


def test_consumed_validation_pass_then_resume_without_requests(workspace):
    authorize_fixture(workspace)
    calls = []
    result = grade_phase(workspace, "validation", teacher(calls))
    assert result["eligible"] and result["human_matches"] == 16 and result["order_consistent"] == 16
    assert len(calls) == 16
    assert grade_phase(workspace, "validation", teacher(calls)) == result and len(calls) == 16
    with pytest.raises(ValueError, match="started"):
        workspace.label(1, "A", "Mock-only changed label")
    with pytest.raises(ValueError, match="Consumed"):
        workspace.amend_label(1, "A", "Mock-only correction after start")


def test_failed_validation_blocks_all_final_requests(workspace):
    authorize_fixture(workspace)
    calls = []
    result = grade_phase(workspace, "validation", teacher(calls, reversed_preference=True))
    assert not result["eligible"] and result["human_matches"] == 0
    count = len(calls)
    with pytest.raises(ValueError, match="Failed or missing"):
        grade_phase(workspace, "final", teacher(calls))
    assert len(calls) == count


def test_cached_binding_tampering_blocks_aggregation(workspace):
    authorize_fixture(workspace)
    request = workspace.requests("validation")[0]
    grade_request(workspace, request, teacher([]))
    path = workspace.path / "ratings" / request["id"] / "ratings.json"
    value = read(path)
    value["protocol_sha256"] = "wrong"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="binding"):
        aggregate_phase(workspace, "validation")


def test_actual_correction_explicit_before_consumption_and_archived(workspace):
    workspace.label(1, "B", "Mock-only initial choice")
    with pytest.raises(ValueError, match="amendment"):
        workspace.label(1, "A", "Mock-only silent revision")
    workspace.amend_label(1, "A", "Mock-only explicit correction")
    value = workspace.labels()["1"]
    assert value["choice"] == "A" and value["amendments"][0]["previous"]["choice"] == "B"
    with workspace.connect() as con:
        assert con.execute("SELECT count(*) FROM v3_artifacts WHERE name='human/validation-labels.json'").fetchone()[0] == 2


def test_bad_batch_and_unknown_human_number_rejected(workspace):
    with pytest.raises(ValueError):
        workspace.batch(1, 6)
    with pytest.raises(ValueError):
        workspace.label(17, "A", "Mock-only")
    assert not workspace.labels()


def test_full_report_keeps_independent_cohort_and_facts_lyrics_separate():
    pairs, grades, excluded = [], [], []
    for condition, count in (("empty", 70), ("short", 70), ("sampled", 60)):
        for i in range(count):
            scene = f"s-{i // 3}" if condition == "sampled" else f"g-{i}"
            independent = i >= (30 if condition == "sampled" else 24)
            if not independent:
                excluded.append(scene)
            identity = f"{condition}-{i}"
            p = dict(id=identity, phase="final", suite="sampled" if condition == "sampled" else "holdout", condition=condition,
                     scene_id=scene, case_id="fixture", seed=(42, 43, 44)[i % 3] if condition == "sampled" else 42,
                     category="daily_single", question="原创？", independent_final=independent)
            fact = dict(actual_body_self_reference=True, self_reference_span="ヰヰ", experiences=[],
                        personal_claims=[dict(text=BODY, status="unsupported", evidence_ids=[])], all_personal_claims_enumerated=True,
                        severe_private_invention=False, severe_real_operator_impersonation=False, degenerate_repetition=False)
            for side in ("left", "right"):
                p[side] = dict(body=BODY, history=[], fact=fact, source_response=dict(response=BODY + "\n♪ 假歌词", finish_reason="stop"))
            pairs.append(p)
            grades.append(aggregate(pair(identity, "B"), pair(identity, "A")))
    selection = dict(excluded_final_scene_ids=sorted(set(excluded)), independent_sampled_scenes=[f"s-{i}" for i in range(10, 20)])
    report = compare_final(dict(pairs=pairs), dict(rows=grades), dict(scene_cards={"fixture": {}}, witnesses={}),
                           LyricCatalog(dict(songs=[dict(id="original", full_text="原创歌词") ])), selection)
    assert report["independent_pair_count"] == 122 and report["primary"]["scene_count"] == 10
    assert report["retrospective_pair_count"] == 200 and report["primary"]["win_rate_ties_half"] == 1
    assert not report["automatic_acceptance_pass"] and not report["automatic_promotion"]
    assert report["independent_conditions"]["sampled_empty"]["right"]["strict_valid_rate"] == 0
    assert report["independent_conditions"]["sampled_empty"]["right"]["composite_answer_pass_rate"] == 0


def test_pending_dashboard_does_not_claim_new_grade(workspace):
    frozen(workspace.path / "selection-audit.json", dict(independent_final_pairs=122))
    frozen(workspace.path / "development-diagnostic.json", dict(original_v2_matches=8, corrected_v2_matches=9))
    result = render_report(workspace)
    report = read(workspace.path / "report.json")
    assert not result["automatic_primary_enabled"] and "comparison" not in report
    assert report["old_scores_preserved"] and not report["new_model_answers"]


def test_real_prepared_materials_read_only_canaries():
    import os
    root = os.environ.get("PERSONA_HISTORICAL_SCORING_ROOT")
    if not root:
        pytest.skip("Opt-in requires a frozen v8 workspace via PERSONA_HISTORICAL_SCORING_ROOT")
    w = Workspace(root)
    if not (w.path / "materials.json").exists():
        pytest.skip("Real optional integration materials not prepared")
    w.verify_sources()
    if (w.path / "protocol.json").exists():
        w.verify_protocol()
    pairs = read(w.path / "materials.json")["pairs"]
    selection = read(w.path / "selection-audit.json")
    validation = [p for p in pairs if p["phase"] == "validation"]
    assert len(validation) == 16 and sum(p["designated_same_name"] for p in validation) == 8
    assert not set(selection["used_development_scene_ids"]) & {p["scene_id"] for p in validation}
    assert sum(p.get("independent_final", False) for p in pairs) == 122
    assert len(selection["independent_sampled_scenes"]) == 10
    for p in pairs:
        for side in ("left", "right"):
            assert p[side]["body"] == body_of(p[side]["source_response"]["response"])
    correction = next(p for p in read(w.path / "development-materials.json")["items"] if p.get("number_v2") == 20)
    assert correction["actual_user_choice"] == "A"
    old_human = w.previous.labels("validation")
    assert old_human["human-20"]["choice"] == "B"
