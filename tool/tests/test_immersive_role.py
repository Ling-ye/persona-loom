"""Immersive behavior, frozen minimal systems and actual-response failure reporting."""
import copy
import html
import json
from collections import Counter
from pathlib import Path

import pytest
from test_dataset_v2 import fixture_config, seed_corpus
from test_persona_singing import PersonaTeacher
from test_role_reconstruction import RoleTeacher

from persona_data.cli import app
from persona_data.dataset_io import validate_export, validate_record
from persona_data.lyrics import import_lyrics
from persona_data.models import Source, digest
from persona_data.persona_policy import PersonaTurnReview, persona_errors, review_errors
from persona_data.pipeline import Dialogues, build_dataset, make_slots
from persona_data.recipe import PersonaPolicy, Recipe, load_recipe
from persona_data.role_behavior import behavior_metrics
from persona_data.role_eval import evaluate_role, evaluation_payload
from persona_data.role_review import ExpressionReviews
from persona_data.store import Store
from persona_data.system_prompts import attach_identity_probes, minimal_system_plan


class ImmersiveTeacher(RoleTeacher, PersonaTeacher):
    def generate(self, prompt, schema):
        result = super().generate(prompt, schema)
        data = json.loads(prompt[prompt.index('{"character"'):])
        if schema is Dialogues:
            slots = {s["slot_id"]: s for s in data["slots"]}
            for candidate in result.samples:
                for annotation in candidate.persona_annotations:
                    annotation.markers = []
                slot = slots[candidate.slot_id]
                if slot.get("identity_probe_users"):
                    for i, text in enumerate(slot["identity_probe_users"]):
                        candidate.messages[2 * i].content = text
                    candidate.fact_evidence_ids = []
                    candidate.experience_annotations = []
                if slot.get("unknown_fact_probe_user"):
                    candidate.messages[-2].content = slot["unknown_fact_probe_user"]
        elif schema is ExpressionReviews:
            for review in result.reviews:
                review.persona_compliance = [PersonaTurnReview(
                    assistant_turn=i, self_reference=True, marker_supported=True,
                    context_appropriate=True, identity_consistent=True,
                ) for i in range(len(review.turns))]
        return result


def immersive_fixture(tmp_path, *, target=12):
    cfg = fixture_config(tmp_path)
    cfg.sources.append(Source(id="lyrics", channel="local", adapter="local_import", usages=[],
                              options={"content_type": "lyrics"}))
    store = seed_corpus(cfg)
    # Register evidence first so later resource imports cannot reshuffle a tiny fixture's heldout facts.
    store.configure(cfg)
    store.assign_splits(cfg.character.id, store.selected_documents(cfg), cfg.generation.seed)
    store.close()
    folder = tmp_path / "lyric-input"
    folder.mkdir()
    for i in range(3):
        (folder / f"架空の歌{i}.txt").write_text(
            "\n".join(f"架空の歌{i}の光が揺れる{j}" for j in range(20)), encoding="utf-8")
    import_lyrics(cfg, folder, source_id="lyrics")
    recipe = Recipe(name="immersive-test", target=target, turns=[1, 2, 3],
                    organize_observed_dialogues=False,
                    persona={"enabled": True, "self_reference": "Iii", "identity_mode": "immersive",
                             "min_extra_markers_per_reply": 0},
                    experience={"enabled": True, "min_turns": 1},
                    lyrics={"enabled": True, "split_policy": "shared"},
                    system_prompt={"mode": "mixed_minimal", "short_prompt": "You are Rowan, called Iii."})
    path = tmp_path / "immersive.recipe.json"
    path.write_text(recipe.model_dump_json())
    return cfg, path


def build_immersive(tmp_path):
    cfg, path = immersive_fixture(tmp_path)
    teacher = ImmersiveTeacher()
    result = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert result["status"] == "completed"
    provenance = json.loads((Path(result["output"]) / "provenance.json").read_text())
    return cfg, path, result, provenance, teacher


def test_new_preset_and_legacy_defaults():
    recipe = load_recipe(Path(__file__).parents[1] / "configs/isekaijoucho-experience-immersive-singing.recipe.yaml")
    assert recipe.persona.identity_mode == "immersive"
    assert recipe.persona.min_extra_markers_per_reply == 0
    assert recipe.lyrics.enabled and recipe.turns == [1, 2, 3]
    assert recipe.system_prompt.short_prompt == "你是ヰ世界情緒，昵称ヰヰ。"
    assert Recipe().persona.identity_mode == "roleplay" and Recipe().system_prompt.mode == "full"
    with pytest.raises(ValueError, match="enabled persona"):
        Recipe(persona={"identity_mode": "immersive"})


@pytest.mark.parametrize("answer", ['你写着“ヰヰ”。', '这是《ヰヰ》的歌。'])
def test_quotes_and_titles_do_not_count_as_self_name(answer):
    policy = PersonaPolicy(enabled=True, self_reference="ヰヰ", min_extra_markers_per_reply=0)
    annotations = [{"assistant_turn": 0, "self_reference_text": "ヰヰ", "markers": []}]
    errors = persona_errors([{"role": "assistant", "content": answer}], annotations, [], policy, [])
    assert "missing_self_reference" in errors


def test_required_self_name_without_catchphrases_and_identity_fail_closed():
    policy = PersonaPolicy(enabled=True, self_reference="ヰヰ", identity_mode="immersive",
                           min_extra_markers_per_reply=0)
    assert not persona_errors([{"role": "assistant", "content": "ヰヰ想听听你的画。"}],
                              [{"assistant_turn": 0, "self_reference_text": "ヰヰ想", "markers": []}], [], policy, [])
    check = {"assistant_turn": 0, "self_reference": True, "marker_supported": True, "context_appropriate": True}
    for value in (None, False):
        judgment = {"persona_compliance": [check | {"identity_consistent": value}]}
        assert "immersive_identity_review_failed" in review_errors(judgment, 1, True, identity_mode="immersive")
    assert not review_errors({"persona_compliance": [check]}, 1, True)


def test_minimal_system_distribution_is_stable_per_split():
    recipe = Recipe(target=200, system_prompt={"mode": "mixed_minimal", "short_prompt": "角色身份。"})
    slots = make_slots(recipe, 42)
    plan = minimal_system_plan(slots, recipe.system_prompt, 42)
    assert plan == minimal_system_plan(list(reversed(slots)), recipe.system_prompt, 42)
    for split, empty, short in (("train", 120, 40), ("validation", 15, 5), ("test", 15, 5)):
        assert Counter(plan[s["slot_id"]]["mode"] for s in slots if s["split"] == split) == {"empty": empty, "short": short}


def test_only_system_can_be_empty():
    record = {"sample_id": "s", "split": "train", "topic": "daily", "messages": [
        {"role": "system", "content": ""}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"}]}
    assert validate_record(record)["messages"][0]["content"] == ""
    for i in (1, 2):
        changed = copy.deepcopy(record)
        changed["messages"][i]["content"] = ""
        with pytest.raises(ValueError, match="Empty"):
            validate_record(changed)


def test_tiny_preview_preserves_topics_and_reserves_unknown_followup():
    recipe_path = Path(__file__).parents[1] / "configs/isekaijoucho-experience-immersive-singing.recipe.yaml"
    for target in (12, 200):
        recipe = load_recipe(recipe_path, target)
        slots = make_slots(recipe, 42)
        for slot in slots:
            slot["experience_mode"] = "none"
        topics = Counter(s["topic"] for s in slots)
        attach_identity_probes(slots, recipe)
        assert Counter(s["topic"] for s in slots) == topics
        fallback = [s for s in slots if s.get("unknown_fact_probe_user")]
        assert len(fallback) == (1 if target == 12 else 0)
        assert all(s["topic"] == "daily" and s["turns"] >= 2 for s in fallback)


def test_live_pipeline_fixture_has_complete_behavior_and_identity_probe(tmp_path):
    _, _, result, provenance, _ = build_immersive(tmp_path)
    report = validate_export(result["output"])
    assert report["counts"] == {"train": 10, "validation": 1, "test": 1}
    behavior = report["behavior"]
    assert all(behavior[key] == 1 for key in
               ("self_reference_coverage", "identity_consistency", "singing_coverage", "original_lyric_validity"))
    slots = provenance["snapshot"]["experience_plan"]
    probe = next(s for s in slots if s.get("identity_probe"))
    row = next(r for r in provenance["samples"] if r["slot_id"] == probe["slot_id"])
    assert [m["content"] for m in row["messages"] if m["role"] == "user"] == probe["identity_probe_users"]
    assert len(row["messages"]) == 7 and row["experience_mode"] == "none"
    unknown = next(s for s in slots if s.get("unknown_fact_probe_user"))
    row = next(r for r in provenance["samples"] if r["slot_id"] == unknown["slot_id"])
    assert row["messages"][-2]["content"] == unknown["unknown_fact_probe_user"]
    assert row["experience_mode"] == "none"
    assert any(r["messages"][0]["content"] == "" for r in provenance["samples"])
    assert (Path(result["output"]) / "inference_system.txt").read_text().strip() == "You are Rowan, called Iii."
    page = (Path(result["output"]) / "review.html").read_text()
    fact = next(e for e in provenance["evidence"] if e["id"] in next(r["fact_evidence_ids"] for r in provenance["samples"] if r["fact_evidence_ids"]))
    assert html.escape(fact["quote"]) in page and html.escape(fact["url"]) in page


def test_partial_build_resumes_same_system_assignments(tmp_path):
    cfg, path = immersive_fixture(tmp_path)
    partial = build_dataset(cfg, recipe_path=path, teacher=ImmersiveTeacher(), max_new_samples=3)
    store = Store(cfg.workspace)
    try:
        frozen = store.build(partial["build_id"])["snapshot"]["system_prompt_plan"]
    finally:
        store.close()
    complete = build_dataset(cfg, recipe_path=path, teacher=ImmersiveTeacher())
    assert complete["build_id"] == partial["build_id"] and complete["status"] == "completed"
    data = json.loads((Path(complete["output"]) / "provenance.json").read_text())
    assert data["snapshot"]["system_prompt_plan"] == frozen


def test_previous_minimal_system_policy_exports_remain_valid(tmp_path, monkeypatch):
    import persona_data.pipeline as pipeline
    import persona_data.system_prompts as systems

    with monkeypatch.context() as previous:
        previous.setattr(pipeline, "SYSTEM_POLICY", "split-minimal-systems-v1")
        previous.setattr(systems, "SYSTEM_POLICY", "split-minimal-systems-v1")
        _, _, result, data, _ = build_immersive(tmp_path)
    assert data["snapshot"]["system_prompt_policy_version"] == "split-minimal-systems-v1"
    assert validate_export(result["output"])["counts"] == {"train": 10, "validation": 1, "test": 1}


def test_system_tamper_rejected_after_recomputed_checksum(tmp_path):
    _, _, result, data, _ = build_immersive(tmp_path)
    root = Path(result["output"])
    next(iter(data["snapshot"]["system_prompt_plan"].values()))["content"] = "Injected prompt"
    (root / "provenance.json").write_text(json.dumps(data))
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"]["provenance.json"] = digest((root / "provenance.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="System prompt plan"):
        validate_export(root)


def test_unknown_probe_tamper_rejected_after_recomputed_checksum(tmp_path):
    _, _, result, data, _ = build_immersive(tmp_path)
    root = Path(result["output"])
    slot = next(s for s in data["snapshot"]["experience_plan"] if s.get("unknown_fact_probe_user"))
    slot["unknown_fact_probe_user"] = "A changed unknown-information question."
    (root / "provenance.json").write_text(json.dumps(data))
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"]["provenance.json"] = digest((root / "provenance.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unknown-information probe"):
        validate_export(root)


def test_model_failure_metrics_preserve_all_answers_and_cache_variants(tmp_path):
    cfg, _, result, provenance, _ = build_immersive(tmp_path)
    original = next(r for r in provenance["samples"] if r["split"] == "test")
    messages = [dict(m) for m in original["messages"]]
    messages[0]["content"] = ""
    for m in messages:
        if m["role"] == "assistant":
            m["content"] = "A real model answer without its required behaviors."
    submitted = [{"sample_id": original["sample_id"], "messages": messages}]
    payload = evaluation_payload(provenance, submitted, "empty")
    assert payload["expected_systems"][original["sample_id"]]["content"] == ""
    assert all(m["content"].startswith("A real model") for m in payload["candidates"][0]["messages"] if m["role"] == "assistant")
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps(submitted[0]) + "\n")
    output = tmp_path / "empty-scores"
    report = evaluate_role(cfg, result["build_id"], responses, output, ImmersiveTeacher(), "empty")
    assert report["behavior"]["self_reference_coverage"] == 0
    assert report["behavior"]["singing_coverage"] == 0
    assert report["both_passed"] == 0 and report["system_variant"] == "empty"
    assert json.loads((output / "responses.json").read_text()) == submitted
    with pytest.raises(ValueError, match="system differs"):
        evaluation_payload(provenance, submitted, "short")
    submitted[0]["messages"][0]["content"] = provenance["snapshot"]["recipe"]["system_prompt"]["short_prompt"]
    responses.write_text(json.dumps(submitted[0]) + "\n")
    with pytest.raises(ValueError, match="inputs changed"):
        evaluate_role(cfg, result["build_id"], responses, output, ImmersiveTeacher(), "short")


@pytest.mark.parametrize("reply", ["ヰヰ想听听。", "ヰヰ想听听。\n♪ fabricated", "你好。\n♪ 原创一句ヰヰ"])
def test_singing_failures_and_lyric_name_do_not_hide_body_failures(reply):
    recipe = Recipe(persona={"enabled": True, "self_reference": "ヰヰ", "identity_mode": "immersive",
                             "min_extra_markers_per_reply": 0}, lyrics={"enabled": True})
    library = {"lines": [{"song_id": "original-demo", "text": "原创一句ヰヰ"}]}
    records = [{"sample_id": "s", "messages": [{"role": "assistant", "content": reply}],
                "review": {"persona_compliance": [{"assistant_turn": 0, "identity_consistent": False}]}}]
    report = behavior_metrics(records, recipe, library)
    assert report["behavior_passed"] == 0 and report["identity_consistency"] == 0
    if reply.startswith("你好"):
        assert report["self_reference_coverage"] == 0 and report["original_lyric_validity"] == 1
    else:
        assert report["original_lyric_validity"] == 0


def test_cli_system_variants_are_explicit():
    from typer.testing import CliRunner
    result = CliRunner().invoke(app, ["evaluate-role", "--help"])
    assert result.exit_code == 0 and "frozen" in result.stdout and "empty" in result.stdout


class OmitWithoutDiagnosticsTeacher(ImmersiveTeacher):
    def __init__(self):
        super().__init__()
        self.missing_feedback_seen = False

    def generate(self, prompt, schema):
        result = super().generate(prompt, schema)
        if schema is Dialogues:
            data = json.loads(prompt[prompt.index('{"character"'):])
            slots = {s["slot_id"]: s for s in data["slots"]}
            target = slots.get("train:000004")
            if target:
                guidance = target.get("retry_feedback", {})
                if "missing_generated_candidate" in guidance.get("reasons", []):
                    self.missing_feedback_seen = True
                    assert "adjacent source context" in guidance["repair_guidance"]
                else:
                    result.samples = [c for c in result.samples if c.slot_id != "train:000004"]
        return result


def test_omitted_candidate_feedback_survives_a_fresh_resume(tmp_path):
    cfg, path = immersive_fixture(tmp_path)
    cfg.generation.max_attempt_factor = 1
    partial = build_dataset(cfg, recipe_path=path, teacher=OmitWithoutDiagnosticsTeacher())
    assert partial["status"] == "insufficient_quality" and partial["accepted"] == 9
    assert next(g for g in partial["gaps"] if g["slot_id"] == "train:000004")["reasons"] == ["missing_generated_candidate"]
    teacher = OmitWithoutDiagnosticsTeacher()
    complete = build_dataset(cfg, recipe_path=path, teacher=teacher)
    assert complete["build_id"] == partial["build_id"] and complete["status"] == "completed"
    assert teacher.missing_feedback_seen


def test_identity_retry_guidance_preserves_synthetic_identity_boundary():
    from persona_data.pipeline import retry_findings
    feedback = retry_findings({"reasons": ["expression_review_rejected_or_incomplete"]}, {"identity_probe": True})
    assert feedback["policy"] == "specific-retry-feedback-v2"
    assert "synthetic character" in feedback["identity_repair_guidance"]
    assert "never assert physical" in feedback["identity_repair_guidance"]
    assert "identity_repair_guidance" not in retry_findings({})
