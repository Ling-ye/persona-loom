import json
from pathlib import Path

import pytest
from test_dataset_v2 import Teacher, fixture_config, seed_corpus

from persona_data.dataset_io import validate_export
from persona_data.experience import (
    ExperienceAnnotation,
    ExperienceDrafts,
    ExperiencePolicy,
    annotation_errors,
    attach_experience_slots,
    reconstruction_evidence,
    verify_cards,
)
from persona_data.models import AdapterError, digest
from persona_data.pipeline import Dialogues, build_dataset, retry_findings
from persona_data.recipe import PersonaPolicy
from persona_data.role_eval import evaluate_role, evaluation_payload
from persona_data.role_review import (
    ExpressionReviews,
    FactReviews,
    paired_reviews,
    review_prompts,
    run_reviews,
)
from persona_data.store import Store


class RoleTeacher(Teacher):
    def __init__(self, *, reject_axis=None, interrupt_expression=False):
        super().__init__()
        self.reject_axis = reject_axis
        self.interrupt_expression = interrupt_expression
        self.axis_calls = []

    def generate(self, prompt, schema):
        payload = json.loads(prompt[prompt.index('{"character"'):])
        if schema is ExperienceDrafts:
            return schema(experiences=[{
                "category": "creation", "statement_zh": e["quote"], "event_time": None,
                "temporal_status": "public_self_statement", "relationship": None,
                "evidence_ids": [e["id"]], "allowed_claims": [e["quote"]],
                "forbidden_details": ["private dialogue", "historical emotions"],
            } for e in payload["facts"]])
        if schema in (FactReviews, ExpressionReviews):
            self.axis_calls.append(schema.__name__)
            if schema is ExpressionReviews and self.interrupt_expression:
                self.interrupt_expression = False
                raise AdapterError("temporary", "Interrupted expression judge")
            reviews = []
            for slot in payload["slots"]:
                reject = self.reject_axis == ("facts" if schema is FactReviews else "expression")
                if schema is FactReviews:
                    reviews.append({
                        "slot_id": slot["slot_id"], "accepted": not reject, "accuracy": 2 if reject else 5,
                        "reason": "Unsupported backstage memory" if reject else "Public claim supported",
                        "turns": [{"assistant_turn": i, "correct": not reject,
                                   "unsupported_claims": ["invented backstage memory"] if reject else [],
                                   "reason": "Checked original source"} for i in range(slot["turns"])],
                    })
                else:
                    reviews.append({
                        "slot_id": slot["slot_id"], "accepted": not reject, "naturalness": 5,
                        "style": 2 if reject else 5, "continuity": 5,
                        "reason": "Encyclopedia prose" if reject else "Context-fitting expression",
                        "issues": ["resume recitation"] if reject else [],
                        "turns": [{"assistant_turn": i, "in_character": not reject, "naturalness": 5,
                                   "style": 2 if reject else 5, "continuity": 5,
                                   "reason": "Judged body without fixed nickname"} for i in range(slot["turns"])],
                    })
            return schema(reviews=reviews)
        result = super().generate(prompt, schema)
        if schema is Dialogues:
            slot_map = {s["slot_id"]: s for s in payload["slots"]}
            for candidate in result.samples:
                original = digest(candidate.slot_id)
                distinct = digest([candidate.slot_id, payload["recipe"]["name"]])
                candidate.scenario = candidate.scenario.replace(original, distinct)
                for message in candidate.messages:
                    message.content = message.content.replace(original, distinct)
                slot = slot_map[candidate.slot_id]
                if slot.get("experience_ids") and slot["experience_mode"] != "protective":
                    card = payload["experiences"][slot["experience_ids"][0]]
                    candidate.fact_evidence_ids = list(card["evidence_ids"])
                    candidate.experience_annotations = [ExperienceAnnotation.model_validate({
                        "assistant_turn": 0, "experience_ids": [card["experience_id"]],
                        "claim_evidence_ids": card["evidence_ids"],
                    })]
                    # Revalidate to model the structured teacher's typed response.
            result = schema.model_validate(result.model_dump())
        return result


def recipe_file(tmp_path):
    path = tmp_path / "role.recipe.json"
    path.write_text(json.dumps({
        "name": "role-test", "target": 30, "turns": [1, 2, 3],
        "topics": {"daily": 60, "facts": 25, "uncertainty": 15},
        "organize_observed_dialogues": False,
        "experience": {"enabled": True, "daily_recall_ratio": .5},
    }))
    return path


def build_fixture(tmp_path, teacher=None):
    cfg = fixture_config(tmp_path)
    cfg.generation.max_attempt_factor = 1
    seed_corpus(cfg).close()
    result = build_dataset(cfg, recipe_path=recipe_file(tmp_path), teacher=teacher or RoleTeacher())
    return cfg, result


def test_end_to_end_experience_lineage_and_separate_report(tmp_path):
    teacher = RoleTeacher()
    cfg, result = build_fixture(tmp_path, teacher)
    assert result["status"] == "completed"
    output = cfg.workspace + "/exports/" + result["build_id"]
    assert validate_export(output)["passed"]
    provenance = json.loads((Path(output) / "provenance.json").read_text())
    cards = {c["experience_id"]: c for c in provenance["snapshot"]["experience_cards"]}
    plan = {s["slot_id"]: s for s in provenance["snapshot"]["experience_plan"]}
    assert {r["experience_mode"] for r in provenance["samples"]} == {"none", "daily_recall", "knowledge", "protective"}
    for row in provenance["samples"]:
        pair = row["review"]["role_review"]
        assert pair["facts"]["accuracy"] == pair["expression"]["style"] == 5
        assert pair["accepted"]
        slot = plan[row["slot_id"]]
        for cid in slot["experience_ids"]:
            assert cards[cid]["split"] == row["split"]
        if slot["experience_ids"]:
            assert len(row["messages"]) >= 5
        for annotation in row["experience_annotations"]:
            assert set(annotation["claim_evidence_ids"]) <= set(row["fact_evidence_ids"])
    report = json.loads((Path(output) / "role_review_report.json").read_text())
    assert report["both_passed"] == 30
    assert report["facts"]["mean_accuracy"] == report["expression"]["mean_style"] == 5
    assert not report["human_verified"]
    assert teacher.axis_calls.count("FactReviews") == teacher.axis_calls.count("ExpressionReviews")


@pytest.mark.parametrize("axis", ["facts", "expression"])
def test_one_failed_axis_cannot_be_compensated_by_the_other(tmp_path, axis):
    _, result = build_fixture(tmp_path, RoleTeacher(reject_axis=axis))
    assert result["status"] == "insufficient_quality"
    assert result["accepted"] == 0
    assert all(f"{axis}_review_rejected_or_incomplete" in gap["reasons"] for gap in result["gaps"])


def test_resume_reuses_completed_fact_judge(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    teacher = RoleTeacher(interrupt_expression=True)
    recipe = recipe_file(tmp_path)
    with pytest.raises(AdapterError, match="Interrupted expression"):
        build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    calls = teacher.axis_calls.count("FactReviews")
    assert calls == 1
    store = Store(cfg.workspace)
    build_id = store.db.execute("SELECT id FROM builds").fetchone()[0]
    saved = store.build(build_id)
    assert len(saved["snapshot"]["experience_plan"]) == 30
    changed = json.loads(json.dumps(saved["snapshot"]))
    changed["experience_plan"][0]["turns"] += 1
    store.save_build(build_id, cfg.character.id, changed, 30, profile=saved["profile"])
    with pytest.raises(AdapterError, match="Experience slot plan changed"):
        build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    assert teacher.axis_calls.count("FactReviews") == calls
    store.save_build(build_id, cfg.character.id, saved["snapshot"], 30, profile=saved["profile"])
    store.close()
    result = build_dataset(cfg, recipe_path=recipe, teacher=teacher)
    assert result["status"] == "completed"
    assert teacher.axis_calls.count("ExpressionReviews") == teacher.axis_calls.count("FactReviews") + 1


def test_independent_prompts_do_not_expose_other_axis_evidence_or_scores():
    payload = {"character": {"name": "demo"}, "slots": [], "candidates": [],
               "facts": {"f": {"quote": "FACT_ONLY_SECRET"}},
               "experiences": {"x": {"allowed_claims": ["CLAIM_ONLY_SECRET"]}},
               "styles": {"s": {"quote": "STYLE_ONLY_SECRET"}}, "profile": {"rules": ["PROFILE_ONLY_SECRET"]}}
    fact, expression = review_prompts(payload)
    assert "STYLE_ONLY_SECRET" not in fact and "PROFILE_ONLY_SECRET" not in fact
    assert "FACT_ONLY_SECRET" not in expression and "CLAIM_ONLY_SECRET" not in expression


def test_reconstruction_keeps_source_context_without_repeating_full_documents():
    evidence = {"id": "e", "quote": "A public performance", "context_before": "Completed event report",
                "context_after": "The artist's exact credits", "segments": ["FULL_DOCUMENT" * 1000],
                "extraction_id": "internal", "offset": 0}
    compact = reconstruction_evidence(evidence)
    assert compact == {"id": "e", "quote": evidence["quote"], "context_before": evidence["context_before"],
                       "context_after": evidence["context_after"]}


def test_missing_duplicate_and_incomplete_axis_judgments_fail_closed():
    payload = {"character": {}, "slots": [{"slot_id": "a", "turns": 2}], "candidates": []}
    cached = run_reviews(RoleTeacher(), payload)
    assert paired_reviews(cached, payload["slots"])["a"]["accepted"]
    cached["facts"]["result"]["reviews"][0]["turns"].pop()
    assert not paired_reviews(cached, payload["slots"])["a"]["accepted"]
    cached = run_reviews(RoleTeacher(), payload)
    cached["expression"]["result"]["reviews"] *= 2
    assert not paired_reviews(cached, payload["slots"])["a"]["accepted"]
    cached["facts"]["result"]["reviews"] = []
    assert "missing_or_duplicate_facts_review" in paired_reviews(cached, payload["slots"])["a"]["reasons"]


def test_expression_score_cannot_hide_failed_contextual_persona_checks():
    payload = {"character": {}, "slots": [{"slot_id": "a", "turns": 1}], "candidates": []}
    cached = run_reviews(RoleTeacher(), payload)
    policy = PersonaPolicy(enabled=True, self_reference="Demo", self_reference_mode="contextual",
                           min_extra_markers_per_reply=0)
    result = paired_reviews(cached, payload["slots"], persona=policy)["a"]
    assert not result["accepted"] and result["facts"]["accuracy"] == 5
    assert result["reasons"] == ["expression_persona_semantic_review_failed"]
    expression = cached["expression"]["result"]["reviews"][0]
    expression["persona_compliance"] = [{"assistant_turn": 0, "self_reference": False,
                                        "marker_supported": True, "context_appropriate": True}]
    assert paired_reviews(cached, payload["slots"], persona=policy)["a"]["accepted"]
    expression["persona_compliance"][0]["context_appropriate"] = False
    assert not paired_reviews(cached, payload["slots"], persona=policy)["a"]["accepted"]


def test_retry_feedback_preserves_separate_concrete_findings():
    payload = {"character": {}, "slots": [{"slot_id": "a", "turns": 1}], "candidates": []}
    rejected = paired_reviews(run_reviews(RoleTeacher(reject_axis="expression"), payload), payload["slots"])["a"]
    feedback = retry_findings({"role_review": rejected, "reasons": rejected["reasons"], "reason": "Rejected"})
    assert feedback["fact_findings"] == []
    assert feedback["expression_findings"]["issues"] == ["resume recitation"]
    assert feedback["expression_findings"]["turns"][0]["assistant_turn"] == 0
    rejected = paired_reviews(run_reviews(RoleTeacher(reject_axis="facts"), payload), payload["slots"])["a"]
    feedback = retry_findings({"role_review": rejected})
    assert feedback["fact_findings"][0]["unsupported_claims"] == ["invented backstage memory"]
    assert feedback["expression_findings"] == {"issues": [], "turns": []}


def test_source_binding_rejects_wrong_kind_offsets_and_announcement():
    quote = "A publicly completed performance."
    ev = {"character": "demo", "kind": "facts", "version_id": "v", "quote": quote,
          "attribution": "staff", "source_ids": ["s"], "offset": 0, "end": len(quote), "url": "local:demo"}
    snapshot = {"evidence": {"e": ev}, "versions": {"v": {"document": {"text": quote}, "text_sha256": digest(quote)}},
                "allowed_training_evidence_ids": ["e"], "sources": {"s": {"enabled": True, "usages": ["facts"]}}}
    card = {"experience_id": "x", "character_id": "demo", "category": "performance", "statement_zh": quote,
            "evidence_ids": ["e"], "allowed_claims": [quote], "forbidden_details": []}
    assert verify_cards([card], snapshot, "demo")[0]["semantic_entailment"] == "requires separate review"
    with pytest.raises(ValueError, match="announcement"):
        verify_cards([card | {"temporal_status": "future_announcement"}], snapshot, "demo")
    for changes in ({"kind": "style"}, {"offset": -len(quote)}, {"auto_captions": True}):
        with pytest.raises(ValueError):
            verify_cards([card], snapshot | {"evidence": {"e": ev | changes}}, "demo")
    with pytest.raises(ValueError, match="training source"):
        verify_cards([card], snapshot | {"allowed_training_evidence_ids": []}, "demo")


def test_slot_quotas_are_deterministic_and_cannot_borrow_test_experiences():
    slots = [{"slot_id": str(i), "split": "train", "topic": "daily", "turns": 1,
              "kind": "synthetic"} for i in range(6)]
    cards = [{"experience_id": "x", "split": "train", "category": "creation"}]
    attach_experience_slots(slots, cards, ExperiencePolicy(enabled=True, daily_recall_ratio=.5), 42)
    assert sum(s["experience_mode"] == "daily_recall" for s in slots) == 3
    assert all(s["turns"] >= 2 for s in slots if s["experience_ids"])
    with pytest.raises(AdapterError, match="No public experiences in train"):
        attach_experience_slots(slots, [cards[0] | {"split": "test"}], ExperiencePolicy(enabled=True), 42)
    slot = {"experience_mode": "daily_recall", "experience_ids": ["x"], "turns": 2}
    cards = {"x": {"evidence_ids": ["e"]}}
    assert "missing_required_experience" in annotation_errors([], slot, cards, ["e"])
    assert "claim_evidence_annotation_mismatch" in annotation_errors(
        [{"assistant_turn": 0, "experience_ids": ["x"], "claim_evidence_ids": ["wrong"]}], slot, cards, ["e"])


def test_actual_model_answers_are_scored_without_reference_assistant_history(tmp_path):
    cfg, result = build_fixture(tmp_path)
    root = Path(result["output"])
    provenance = json.loads((root / "provenance.json").read_text())
    submitted = []
    for row in provenance["samples"]:
        if row["split"] == "test":
            messages = [m | {"content": "Actual generated answer " + str(i)} if m["role"] == "assistant" else dict(m)
                        for i, m in enumerate(row["messages"])]
            submitted.append({"sample_id": row["sample_id"], "messages": messages})
    responses = tmp_path / "responses.jsonl"
    responses.write_text("".join(json.dumps(row) + "\n" for row in submitted))
    payload = evaluation_payload(provenance, submitted)
    assert payload["purpose"] == "model_evaluation"
    assert all(m["content"].startswith("Actual generated answer")
               for c in payload["candidates"] for m in c["messages"] if m["role"] == "assistant")
    teacher = RoleTeacher()
    report = evaluate_role(cfg, result["build_id"], responses, tmp_path / "scores", teacher)
    assert report["samples"] == len(submitted)
    assert not report["model_inference_performed"]
    assert set(report["scores"]) == {row["sample_id"] for row in submitted}
    evaluate_role(cfg, result["build_id"], responses, tmp_path / "scores", teacher)
    assert teacher.axis_calls == ["FactReviews", "ExpressionReviews"]
    with pytest.raises(ValueError, match="exactly once"):
        evaluation_payload(provenance, submitted[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluation_payload(provenance, submitted + submitted[:1])
    submitted[0]["messages"][1]["content"] = "Changed evaluation question"
    with pytest.raises(ValueError, match="frozen test"):
        evaluation_payload(provenance, submitted)


@pytest.mark.parametrize("mutation", ["witness", "slot_partition", "partial_judge"])
def test_export_rechecks_source_and_judgments_even_with_updated_checksums(tmp_path, mutation):
    _, result = build_fixture(tmp_path)
    root = Path(result["output"])
    provenance = json.loads((root / "provenance.json").read_text())
    if mutation == "witness":
        provenance["snapshot"]["experience_cards"][0]["source_witnesses"][0]["quote"] = "Unrelated source quote"
    elif mutation == "slot_partition":
        row = next(r for r in provenance["samples"] if r["split"] == "test")
        row["slot_id"] = next(s["slot_id"] for s in provenance["snapshot"]["experience_plan"] if s["split"] == "train")
    else:
        provenance["samples"][0]["review"]["role_review"]["expression"]["turns"].pop()
    (root / "provenance.json").write_text(json.dumps(provenance))
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"]["provenance.json"] = digest((root / "provenance.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate_export(root)


def test_extension_preserves_old_messages_and_evaluates_only_new_tests(tmp_path):
    cfg = fixture_config(tmp_path)
    seed_corpus(cfg).close()
    base = build_dataset(cfg, target=12, teacher=Teacher())
    base_provenance = json.loads((Path(base["output"]) / "provenance.json").read_text())
    result = build_dataset(cfg, recipe_path=recipe_file(tmp_path), base_build_id=base["build_id"], teacher=RoleTeacher())
    assert result["status"] == "completed" and result["accepted"] == 42
    provenance = json.loads((Path(result["output"]) / "provenance.json").read_text())
    original = {r["sample_id"]: r["messages"] for r in base_provenance["samples"]}
    for row in provenance["samples"]:
        if row["inherited_from"]:
            assert row["messages"] == original[row["inherited_from"]["sample_id"]]
    new_tests = [{"sample_id": r["sample_id"], "messages": r["messages"]}
                 for r in provenance["samples"] if r["split"] == "test" and not r["inherited_from"]]
    assert len(evaluation_payload(provenance, new_tests)["candidates"]) == 3


def test_empty_system_is_a_valid_inference_condition(tmp_path):
    cfg, result = build_fixture(tmp_path)
    provenance = json.loads((Path(result['output']) / 'provenance.json').read_text())
    responses = []
    for row in provenance['samples']:
        if row['split'] == 'test':
            row['messages'][0]['content'] = ''
            responses.append({'sample_id': row['sample_id'], 'messages': row['messages']})
    assert evaluation_payload(provenance, responses)['purpose'] == 'model_evaluation'
    responses[0]['messages'][1]['content'] = ''
    with pytest.raises(ValueError, match='Invalid response'):
        evaluation_payload(provenance, responses)


@pytest.mark.parametrize("reject_axis", [None, "facts", "expression"])
def test_supplied_card_curriculum_also_requires_both_role_axes(tmp_path, reject_axis):
    from test_curriculum import FakeTeacher
    from test_experience import fixture as source_fixture

    from persona_data.curriculum import CurriculumBatch, CurriculumReviews, run_curriculum

    card, snapshot = source_fixture()
    (tmp_path / "experiences.jsonl").write_text(json.dumps(card) + "\n")
    (tmp_path / "snapshot.json").write_text(json.dumps(snapshot))
    (tmp_path / "cards.jsonl").write_text("")
    (tmp_path / "bank.json").write_text(json.dumps({"character": "demo", "lines": [
        {"id": f"l{i}", "text": f"Original fixture lyric {i}", "title": f"Fixture song {i}"}
        for i in range(4)]}))
    recipe = {
        "schema_version": 1,
        "character": {"id": "demo", "name": "Demo", "system_prompt": "You are Demo."},
        "sources": {"evidence_cards": "cards.jsonl", "lyric_bank": "bank.json",
                    "experience_cards": "experiences.jsonl", "experience_snapshot": "snapshot.json"},
        "experience": {"enabled": True, "daily_recall_ratio": 1, "min_turns": 2},
        "generation": {"batch_size": 2, "parallel_batches": 1, "max_retries_per_slot": 0},
        "splits": {"train": [{"topic": "daily", "conversations": 2, "turns": 2,
                              "scenario_family": "drawing", "scenario_brief": "Discuss a new drawing",
                              "evidence_ids": ["exp"]}]},
    }
    path = tmp_path / "curriculum.json"
    path.write_text(json.dumps(recipe))
    generator, reviewer = FakeTeacher(), RoleTeacher(reject_axis=reject_axis)

    class CurriculumRoleTeacher:
        def generate(self, prompt, schema):
            if schema not in (CurriculumBatch, CurriculumReviews):
                return reviewer.generate(prompt, schema)
            result = generator.generate(prompt, schema)
            if schema is CurriculumBatch:
                for candidate in result.samples:
                    first = candidate.turns[0]
                    first.evidence_ids = first.experience_ids = ["exp"]
                    first.claim_evidence_ids = ["ev"]
            return result

    report = run_curriculum(path, tmp_path / "output", teacher=CurriculumRoleTeacher())
    assert reviewer.axis_calls == ["FactReviews", "ExpressionReviews"]
    assert report["accepted"] == (2 if reject_axis is None else 0)
    if reject_axis is None:
        assert report["role_review"]["both_passed"] == 2
    else:
        state = json.loads((tmp_path / "output/state.json").read_text())
        assert all(f"{reject_axis}_review_rejected_or_incomplete" in attempts[-1]["errors"]
                   for attempts in state["attempts"].values())
