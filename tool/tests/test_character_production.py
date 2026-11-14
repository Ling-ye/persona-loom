"""Production gates are tested using synthetic records, never claimed as real role samples."""
import copy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from test_character_pipeline import character_store as character_store
from test_character_review import review_fixture
from test_character_voice import voice_plan
from test_character_voice import voice_store as voice_store

from persona_data.loom.character import character_for
from persona_data.loom.character_archive import seal_directory
from persona_data.loom.character_authorization import (
    authorization_at,
    register_authorization,
    verify_sample_receipt,
)
from persona_data.loom.character_build import freeze_inputs
from persona_data.loom.character_data_review import first_pass_report
from persona_data.loom.character_prepare import SourceSelection
from persona_data.loom.character_production import near_duplicate, production_plan_errors
from persona_data.loom.character_review import import_samples
from persona_data.loom.contracts import AgentContext, Recipe
from persona_data.loom.pilot import quota_slots
from persona_data.loom.pilot_diagnostic import verify_bundle
from persona_data.loom.store import Store, read_rows, write_json, write_rows
from persona_data.models import digest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def production_recipe():
    return Recipe.model_validate(yaml.safe_load((CONFIGS / "amiya-ep08-prod-v1.recipe.yaml").read_text()))


def test_scene_category_turn_and_cross_tag_quotas():
    recipe = production_recipe()
    slots = quota_slots(recipe)
    assert len(slots) == 360 and len({s["id"] for s in slots}) == 360
    for split, size in recipe.targets.items():
        rows = [s for s in slots if s["split"] == split]
        assert Counter(s["scene_mode"] for s in rows) == {"daily": size * .4, "task": size * .4, "knowledge": size * .2}
        assert Counter(s["category"] for s in rows) == {k: size * v for k, v in recipe.token_mixture.items()}
        for category in ("alignment", "reaction", "memory", "general"):
            assert Counter(s["scene_mode"] for s in rows if s["category"] == category)["daily"] == sum(
                s["category"] == category for s in rows) // 2
        assert sum(s["identity_focus"] == "confirm" for s in rows) >= size * .1
        assert sum(s["identity_focus"] == "refuse_switch" for s in rows) >= size * .1
        assert sum(bool(s["boundary_focus"]) for s in rows) >= size * .2
    pilot = slots[:12]
    assert set(s["category"] for s in pilot) == set(recipe.token_mixture)
    assert any(s["turns"] == 12 for s in pilot) and any(s["turns"] == 1 for s in pilot)
    assert any(2 <= s["turns"] <= 6 for s in pilot)
    assert any(s["interlocutor"] == "stranger" for s in pilot)
    assert {s["split"] for s in pilot} == {"train", "validation"}


def test_agent_authorization_is_not_a_human_receipt(character_store, tmp_path):
    store, cfg, _ = character_store
    recipe, bundle, draft, _ = review_fixture(store, cfg, tmp_path)
    path = tmp_path / "labels.json"
    write_json(path, draft)
    with pytest.raises(ValueError, match="authorization"):
        import_samples(store, recipe, bundle, path, reviewer="agent")
    authorization = {"kind": "character_data_authorization_v1", "origin": "current_conversation_user_message",
        "user_statement": "Fixture explicit delegation", "reviewer": "agent", "scopes": ["data_calibration", "data_admission"],
        "model_human_review_authorized": False, "recipe_sha256": digest(recipe.model_dump(mode="json")),
        "character_sha256": character_for(store, recipe=recipe).fingerprint}
    auth_path = tmp_path / "authorization.json"
    write_json(auth_path, authorization)
    auth = register_authorization(store, recipe, auth_path)
    result = import_samples(store, recipe, bundle, path, reviewer="agent", authorization_id=auth)
    receipt = store.get("character_sample_review", result["review_id"])
    assert receipt["reviewer"] == "agent" and not store.objects("human_review")
    verify_sample_receipt(store, recipe, receipt)
    changed = recipe.model_copy(update={"id": "changed"})
    with pytest.raises(ValueError, match="stale"):
        authorization_at(store, changed, auth, "data_admission")
    stale = copy.deepcopy(receipt)
    stale["decisions"][0]["record_sha256"] = "stale"
    with pytest.raises(ValueError, match="changed"):
        verify_sample_receipt(store, recipe, stale)
    stale = copy.deepcopy(receipt)
    stale["decisions"][0]["accepted"] = False
    with pytest.raises(ValueError, match="rejection"):
        verify_sample_receipt(store, recipe, stale)


def test_first_pass_excludes_repairs_and_later_milestones(tmp_path):
    recipe = production_recipe()
    with Store(tmp_path / "store") as store:
        records = [{"id": "r", "plan": {"id": "p"}}]
        for plan, record in (("p", "r"), ("later", "other")):
            row = dict(id=plan, recipe_id=recipe.id, plan_id=plan, attempt=0, record_id=record, status="accepted")
            store.put("attempt_outcome", plan, row)
        assert first_pass_report(store, recipe, records)["first_pass"] == 1
        assert first_pass_report(store, recipe, records)["semantic_attempts"] == 1
        store.put("suffix_repair", "r", {"target_record_id": "r"})
        assert first_pass_report(store, recipe, records)["first_pass"] == 0


def test_production_opening_guard_includes_nonselected_validation(tmp_path):
    recipe = production_recipe()
    old = "这是一个足够长的验证开场，我们在屋顶讨论明天的物资安排。"
    assert near_duplicate(old, old.replace("。", "！"))
    recipe.production.excluded_openings = [old]
    planned = type("Planned", (), {"opening": old, "fact_ids": []})()
    with Store(tmp_path / "store") as store:
        errors = production_plan_errors(store, recipe, {"id": "p", "primary_fact_id": "required"}, planned)
    assert "opening_reuses_historical_preview" in errors
    assert "required_primary_fact_not_selected" in errors


def test_snapshot_resume_and_tamper(tmp_path):
    config = tmp_path / "cfg.json"
    write_json(config, {"fixture": True})
    output = tmp_path / "build"
    factory = tmp_path / "factory"
    freeze_inputs(output, {"config": config}, factory, tmp_path / "base", resume=False)
    before = (output / "snapshot/manifest.json").read_bytes()
    freeze_inputs(output, {"config": config}, factory, tmp_path / "base", resume=True)
    assert (output / "snapshot/manifest.json").read_bytes() == before
    write_json(config, {"changed": True})
    with pytest.raises(ValueError, match="new version"):
        freeze_inputs(output, {"config": config}, factory, tmp_path / "base", resume=True)


def test_source_selection_legacy_serialization_and_bundle_file_set(tmp_path):
    raw = dict(source_id="fixture", quote="原文", statement="断言", kind="fact", knowledge_status="experienced",
               known_from_quote="原文", known_at_chapter=0, event_time="第0章", access_reason="亲历")
    selected = SourceSelection.model_validate(raw)
    assert "fact_topic" not in selected.model_dump()
    assert digest(SourceSelection.model_validate(selected.model_dump()).model_dump()) == digest(selected.model_dump())
    root = tmp_path / "archive"
    root.mkdir()
    write_json(root / "record.json", raw)
    seal_directory(root, "fixture")
    verify_bundle(root)
    write_json(root / "unexpected.json", {})
    with pytest.raises(ValueError, match="file set"):
        verify_bundle(root)


def test_real_factory_bundle_and_import_preserve_all_assistant_input(character_store, tmp_path, monkeypatch):
    from lf_tools.config import Bundle
    from lf_tools.data import build, validate
    from test_character_pipeline import freeze_fixture

    from persona_data.loom.character_training import write_experiments
    store, cfg, _ = character_store
    suites = freeze_fixture(store, cfg, tmp_path)
    raw = yaml.safe_load((CONFIGS / "amiya-ep08.recipe.yaml").read_text())
    raw.update(character_id=cfg["character"]["id"], behavior_id=cfg["character"]["behavior_id"])
    raw["pilot"]["reserved_suite"] = str(suites / "heldout")
    recipe = Recipe.model_validate(raw)
    out = tmp_path / "export"
    assets = tmp_path / "explicit-assets"
    monkeypatch.setenv("LLM_TRAINING_ASSETS", str(assets))
    write_experiments(store, recipe, tmp_path / "factory", tmp_path / "base", out)
    assert yaml.safe_load((out / "runtime.yaml").read_text())["gpu_lock"] == str(assets / "artifacts/gpu.lock")
    assert yaml.safe_load((out / "sft.yaml").read_text())["workspace"] == str(assets / "artifacts")
    data = yaml.safe_load((out / "data.yaml").read_text())
    records = []
    for split, users in (("train", ["合计三盒再加两盒。", "改为加四盒。"]),
                         ("validation", ["雨天想在船舱听一会儿音乐。", "我选择安静坐着。"] )):
        messages = [m for user in users for m in ({"role": "user", "content": user},
                    {"role": "assistant", "content": "博士，这是工程夹具，不代表真实角色回复。"})]
        records.append({"id": split, "split": split, "category": "general", "group_id": split,
                        "input_policy": "no_identity_v1", "student_system_mode": "empty",
                        "student_context": AgentContext().model_dump(mode="json"),
                        "supervision": "all_assistant", "messages": messages, "review": {"accepted": True}})
    source = tmp_path / "source.jsonl"
    write_rows(source, records)
    data.update(targets={"train": 1, "validation": 1}, sources=[{"path": str(source), "format": "persona_records"}])
    write_json(tmp_path / "data.yaml", data)
    experiment = yaml.safe_load((out / "sft.yaml").read_text())
    for key in ("runtime", "training", "evaluation", "character"):
        experiment[key] = str(out / experiment[key])
    experiment["data"] = "data.yaml"
    write_json(tmp_path / "import.yaml", experiment)
    bundle = Bundle(tmp_path / "import.yaml")
    imported = tmp_path / "imported"
    build(bundle, imported)
    assert validate(imported)["complete"]
    actual = read_rows(imported / "records.jsonl")
    assert [r["messages"] for r in actual] == [r["messages"] for r in records]
    assert all(r["supervision"] == "all_assistant" for r in actual)
    # Exercise the actual CLI subprocess, including its cross-project input-policy import.
    import sys
    import lf_tools
    from persona_data.loom.character_build import factory_check
    factory = tmp_path / "factory"
    (factory / "project").mkdir(parents=True, exist_ok=True)
    (factory / "project/src").symlink_to(Path(lf_tools.__file__).resolve().parents[1], target_is_directory=True)
    (factory / ".venv").symlink_to(Path(sys.prefix), target_is_directory=True)
    cli_output = tmp_path / "cli-import";cli_output.mkdir()
    imported_cli = factory_check(factory, tmp_path / "import.yaml", cli_output, "import")
    assert validate(imported_cli)["complete"]
    assert read_rows(imported_cli / "records.jsonl") == actual


def test_parent_extension_preserves_validation_and_regenerates_history(voice_store, tmp_path):
    from persona_data.loom.character_voice_preview import preview_plans
    store, character = voice_store
    evidence = next(e for e in store.objects("evidence") if e["split"] == "validation")
    plan = voice_plan(store, character).model_copy(update={"split": "validation", "evidence_ids": [evidence["id"]],
                                                         "group_ids": evidence["group_ids"]})
    record = {"id": "parent", "plan": plan.model_dump(mode="json"),
              "messages": [{"role": "user", "content": plan.opening}, {"role": "assistant", "content": "旧版回答不应进入新计划"}]}
    baseline = tmp_path / "parent"
    baseline.mkdir()
    write_rows(baseline / "records.jsonl", [record])
    write_rows(baseline / "evidence.jsonl", [evidence])
    seal_directory(baseline, "character_voice_preview_v1")
    parents = tmp_path / "parents.json"
    write_json(parents, [{"record_id": "parent", "record_sha256": digest(record), "turns": 12,
                          "development": ["用户后来更正自己提供的信息"]}])
    binding, plans = preview_plans(store, character.id, baseline, {"model": "fixture"}, parents=parents)
    new, original = plans[0]
    assert new.turns == 12 and new.split == "validation" and original is None
    assert new.group_ids == plan.group_ids and new.evidence_ids == plan.evidence_ids
    assert "旧版回答" not in str(new.model_dump())
    assert binding["parent_extensions"][0]["record_sha256"] == digest(record)
    changed = [{"record_id": "parent", "record_sha256": "stale", "turns": 3, "development": []}]
    write_json(parents, changed)
    with pytest.raises(ValueError, match="hash changed"):
        preview_plans(store, character.id, baseline, {"model": "fixture"}, parents=parents)


def test_build_has_named_required_options_and_no_formal_train_entry(tmp_path):
    from click import unstyle
    from typer.testing import CliRunner

    from persona_data.loom.character_build import factory_check
    from persona_data.loom.cli import app
    result = CliRunner().invoke(app, ["character-build", "--help"])
    assert result.exit_code == 0
    help_text = unstyle(result.stdout)
    assert "--workspace" in help_text and "--until" in help_text
    with pytest.raises(ValueError, match="Unsupported"):
        factory_check(tmp_path, tmp_path / "config.yaml", tmp_path, "train")


def test_actual_audit_receipt_rejects_changed_record_or_call(character_store, tmp_path):
    from persona_data.loom.character_authorization import verify_data_reviews
    from persona_data.loom.character_data_review import audit_input
    store, cfg, _ = character_store
    recipe, _, _, _ = review_fixture(store, cfg, tmp_path)
    authorization = {"kind": "character_data_authorization_v1", "origin": "current_conversation_user_message",
        "user_statement": "Fixture explicit delegation", "reviewer": "agent", "scopes": ["data_calibration", "data_admission"],
        "model_human_review_authorized": False, "recipe_sha256": digest(recipe.model_dump(mode="json")),
        "character_sha256": character_for(store, recipe=recipe).fingerprint}
    path = tmp_path / "auth.json"
    write_json(path, authorization)
    auth = register_authorization(store, recipe, path)
    record = copy.deepcopy(store.objects("accepted")[0])
    record["plan"]["turns"] = 1
    verdict = {"accepted": True, "reason": "Engineering fixture", "voice": "supported", "functional_only": False,
               "turns": [{"assistant_index": 0, "facts": True, "relationship": True, "behavior": True,
                          "memory": True, "expression": True, "reason": "Engineering fixture"}]}
    prompt = "Engineering fixture prompt"
    identity = {"model": "fixture", "effort": "high", "backend": "codex_cli", "external_tools": False}
    inputs = {**audit_input(store, character_for(store, recipe=recipe), record), "audit_round": "admission"}
    store.put("teacher_call", "audit", {"purpose": "character_delegated_admission_v1", "task_data_sha256": digest(inputs),
                                        "prompt": prompt, "prompt_sha256": digest(prompt), "result": verdict, **identity})
    receipt = {"record_id": record["id"], "record_sha256": digest(record), "call_id": "audit",
               "recipe_sha256": authorization["recipe_sha256"], "character_sha256": authorization["character_sha256"],
               "authorization_id": auth, "input_sha256": digest(inputs), "prompt_sha256": digest(prompt),
               "teacher": identity, "audit_round": "admission", **verdict}
    store.put("character_data_review", "review", receipt)
    assert verify_data_reviews(store, recipe, [record])
    changed = copy.deepcopy(record)
    changed["messages"][-1]["content"] += " altered"
    with pytest.raises(ValueError, match="differs"):
        verify_data_reviews(store, recipe, [changed])
    # Rebinding only the record hash must not make an audit of another text valid.
    store.connection.execute("DELETE FROM objects WHERE kind='character_data_review'")
    store.put("character_data_review", "forged", {**receipt, "record_sha256": digest(changed)})
    with pytest.raises(ValueError, match="differs"):
        verify_data_reviews(store, recipe, [changed])


def test_interrupted_gpu_preflight_cannot_start_a_second_step(tmp_path):
    from persona_data.loom.character_build import factory_check
    (tmp_path / "factory-preflight-01").mkdir()
    with pytest.raises(ValueError, match="previous GPU preflight"):
        factory_check(tmp_path, tmp_path / "config.yaml", tmp_path, "preflight")


def test_data_qualified_requires_final_calibration(monkeypatch, tmp_path):
    from persona_data.loom.character_build import production_status
    recipe = production_recipe()
    monkeypatch.setattr("persona_data.loom.character_build.fact_coverage", lambda *_: {"gaps": []})
    with Store(tmp_path) as store:
        store.put("build_event", "release", {"recipe_id": recipe.id, "stage": "release", "status": "complete"})
        assert not production_status(store, recipe)["data_qualified"]
        store.put("build_event", "calibration", {"recipe_id": recipe.id, "stage": "calibration", "status": "complete"})
        assert production_status(store, recipe)["data_qualified"]


def test_neutral_task_follows_actual_content_not_category():
    from persona_data.loom.generation import VoiceAssessment, voice_assessment_errors
    raw = dict(decision="neutral_task", relationship_fit=True, cues=[], generic_patterns=[], rationale="Only arithmetic")
    old = VoiceAssessment.model_validate(raw)
    assert old.model_dump() == raw  # New optional metadata cannot alter a historical hash.
    assert voice_assessment_errors(old, [], {}, ["合计九箱。"], "general")
    functional = VoiceAssessment.model_validate({**raw, "functional_only": True})
    assert not voice_assessment_errors(functional, [], {}, ["更正后合计十箱。"], "memory")
    nonfunctional = functional.model_copy(update={"functional_only": False})
    assert voice_assessment_errors(nonfunctional, [], {}, ["价值分歧不是纯计算。"], "general")


def test_standalone_production_export_cannot_skip_pilot(tmp_path):
    from persona_data.loom.character_authorization import verify_production_admission
    with Store(tmp_path) as store, pytest.raises(ValueError, match="twelve-sample"):
        verify_production_admission(store, production_recipe(), [])


def test_delegated_rejection_uses_new_candidate_before_acceptance(voice_store, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_character_pipeline import FixtureTeacher

    from persona_data.loom.contracts import PersonaSpec, Review
    from persona_data.loom.generation import generate_dialogue
    from persona_data.loom.optimized_generation import generate_slot

    store, character = voice_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    teacher = FixtureTeacher()
    teacher.runtime = SimpleNamespace(check=lambda: None)
    base = generate_dialogue(store, teacher, plan, persona)
    recipe = production_recipe().model_copy(update={"character_id": character.id, "behavior_id": character.behavior_id,
                                                    "scenario_families": character.scenario_families})
    path = tmp_path / "auth.json"
    write_json(path, {"kind": "character_data_authorization_v1", "origin": "current_conversation_user_message",
        "user_statement": "Fixture delegation", "reviewer": "agent", "scopes": ["data_calibration", "data_admission"],
        "model_human_review_authorized": False, "recipe_sha256": digest(recipe.model_dump(mode="json")),
        "character_sha256": character.fingerprint})
    register_authorization(store, recipe, path)
    review = Review(reviewer="fixture", model="fixture", prompt_sha256="fixture", same_source_judge=True,
                    factual_support=True, reaction_fit=True, body_style=True, continuity=True, customization=True,
                    chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[])
    def generate(s, t, p, persona, attempt):
        record = base.model_copy(update={"id": f"candidate-{attempt}"})
        s.put("generated", record.id, record)
        return record
    def audit(s, t, r, record, auth):
        assert not s.objects("accepted")
        return {"accepted": record["id"] == "candidate-1", "reason": "Fixture rejects first candidate"}
    monkeypatch.setattr("persona_data.loom.generation.generate_dialogue", generate)
    monkeypatch.setattr("persona_data.loom.generation.review_dialogue", lambda s,t,r: r.model_copy(update={"reviews": [review]}))
    monkeypatch.setattr("persona_data.loom.character_data_review.audit_record", audit)
    result = generate_slot(store, teacher, recipe, persona, {"id": "fixture"}, plan, lambda _: 20)
    assert result["record_id"] == "candidate-1"
    assert store.get("generated", "candidate-0")
    assert store.get("accepted", plan.id)["id"] == "candidate-1"
    assert {r["attempt"]: r["status"] for r in store.objects("attempt_outcome")} == {0: "rejected", 1: "accepted"}

def test_production_planning_context_includes_related_scenes_but_not_validation(tmp_path):
    from persona_data.loom.planning import previous_interaction_plans
    recipe = production_recipe()
    with Store(tmp_path) as store:
        for i in range(13):
            store.put("plan", recipe.id + f":train:{i:04d}", {
                "id": recipe.id + f":train:{i:04d}", "split": "train",
                "family": "same-family" if i == 0 else "other-family", "category": "reaction",
                "primary_fact_id": "same-fact" if i == 1 else None,
                "interaction_ids": ["same-interaction" if i == 2 else "other-interaction"],
                "user_goal": f"goal {i}", "opening": f"opening {i}", "development": ["later user information"],
                "ending": "finish", "messages": ["old answer must stay out"], "judge_reason": "must stay out"})
        store.put("plan", recipe.id + ":validation:secret", {
            "id": recipe.id + ":validation:secret", "split": "validation", "family": "same-family",
            "category": "reaction", "interaction_ids": ["same-interaction"], "user_goal": "validation secret",
            "opening": "validation secret opening", "development": ["validation later secret"], "ending": "finish"})
        slot = {"split": "train", "family": "same-family", "primary_fact_id": "same-fact",
                "interaction": {"id": "same-interaction"}}
        context = previous_interaction_plans(store, recipe, slot)
        ids = {row["id"] for row in context}
        assert all(recipe.id + f":train:{i:04d}" in ids for i in (0, 1, 2, 12))
        assert "validation secret" not in str(context)
        assert "old answer" not in str(context) and "judge_reason" not in str(context)
        legacy = previous_interaction_plans(store, recipe.model_copy(update={"production": None}), slot)
        assert len(legacy) == 2  # Historical behavior is unchanged; partitions use distinct interaction IDs.


@pytest.mark.parametrize("seed", [0, 42, 132])
def test_v2_memory_has_prior_turn_without_changing_other_quotas(seed):
    old = production_recipe()
    old.seed = seed
    old_dump = old.model_dump(mode="json")
    legacy = quota_slots(old)
    new = old.model_copy(deep=True)
    new.production.version = "character-production/2"
    revised = quota_slots(new)
    assert quota_slots(old) == legacy
    assert old.model_dump(mode="json") == old_dump
    assert any(s["category"] == "memory" and s["turns"] == 1 for s in legacy)
    assert all(s["turns"] >= 2 for s in revised if s["category"] == "memory")
    for fields in (("split", "turns"), ("split", "category"), ("split", "scene_mode"),
                   ("split", "identity_focus"), ("split", "boundary_focus"), ("split", "interlocutor")):
        assert Counter(tuple(s[f] for f in fields) for s in revised) == Counter(
            tuple(s[f] for f in fields) for s in legacy)
    before = {s["id"]: {k:v for k,v in s.items() if k != "turns"} for s in legacy}
    after = {s["id"]: {k:v for k,v in s.items() if k != "turns"} for s in revised}
    assert before == after
    pilot = revised[:12]
    assert {s["category"] for s in pilot} == set(new.token_mixture)
    assert {s["split"] for s in pilot} == {"train", "validation"}
    assert any(s["turns"] == 12 for s in pilot)
    assert any(s["turns"] == 1 for s in pilot)
    assert any(2 <= s["turns"] <= 6 for s in pilot)
    assert any(s["interlocutor"] == "stranger" for s in pilot)


def test_v2_refuses_impossible_turn_reassignment_without_partial_mutation():
    from persona_data.loom.character_production import assign_memory_turns
    rows = [{"id": "m1", "category": "memory", "turns": 1},
            {"id": "m2", "category": "memory", "turns": 1},
            {"id": "k", "category": "knowledge", "turns": 2}]
    before = copy.deepcopy(rows)
    with pytest.raises(ValueError, match="unchanged turn quotas"):
        assign_memory_turns(rows)
    assert rows == before


def test_v2_admission_rejects_a_single_turn_memory_even_if_counts_are_plausible(tmp_path, monkeypatch):
    from persona_data.loom import character_production as production
    recipe = production_recipe()
    recipe.production.version = "character-production/2"
    monkeypatch.setattr(production, "character_for", lambda *args, **kwargs: None)
    row = {"id": "fixture", "plan": {"category": "memory", "turns": 1, "split": "train", "opening": "测试开场"},
           "messages": [{"role": "user", "content": "更正选择。"}, {"role": "assistant", "content": "博士，已核对。"}]}
    with Store(tmp_path / "store") as store, pytest.raises(ValueError, match="memory_requires_prior_turn"):
        production.check_production_records(store, recipe, [row])


def test_production_fact_reuse_is_distinct_from_expression_interaction_reuse():
    from types import SimpleNamespace
    from persona_data.loom.pilot_release import validate_source_reuse
    recipe = production_recipe()
    rows = [SimpleNamespace(plan=SimpleNamespace(interaction_ids=["shared-scene"],
              category="knowledge", primary_fact_id="fact-" + str(i))) for i in range(4)]
    report = validate_source_reuse(recipe, rows)
    assert report["interaction_uses"] == {"shared-scene": 4}
    assert max(report["primary_fact_uses"].values()) == 1
    assert report["source_reuse_policy"] == "production_primary_fact"
    for row in rows:
        row.plan.primary_fact_id = "same-fact"
    with pytest.raises(ValueError, match="primary fact"):
        validate_source_reuse(recipe, rows)


def test_legacy_pilot_still_caps_interaction_reuse():
    from types import SimpleNamespace
    from persona_data.loom.pilot_release import validate_source_reuse
    recipe = production_recipe().model_copy(update={"production": None})
    rows = [SimpleNamespace(plan=SimpleNamespace(interaction_ids=["same"], category="reaction"))
            for _ in range(4)]
    with pytest.raises(ValueError, match="interaction"):
        validate_source_reuse(recipe, rows)


def test_production_knowledge_cannot_omit_primary_fact():
    from types import SimpleNamespace
    from persona_data.loom.pilot_release import validate_source_reuse
    row = SimpleNamespace(plan=SimpleNamespace(interaction_ids=[], category="knowledge",
                                              primary_fact_id=None))
    with pytest.raises(ValueError, match="primary fact"):
        validate_source_reuse(production_recipe(), [row])
