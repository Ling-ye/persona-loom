import copy
import json
from collections import Counter
from pathlib import Path

import pytest
from test_loom_pipeline import FakeTeacher, pack, plan, record, setup
from test_loom_pipeline import store as store

from persona_data.loom.context import IDENTITY, assert_student_messages, render
from persona_data.loom.contracts import (
    AgentContext,
    Memory,
    PilotPolicy,
    Recipe,
    ScenarioPlan,
    StudentInputPolicy,
)
from persona_data.loom.generation import generate_dialogue
from persona_data.loom.identity_evaluation import case_shell, context_cases, validate_main_cases
from persona_data.loom.identity_scoring import acceptance_gates, checkpoint_rank
from persona_data.loom.identity_training import V9_TARGETS, matched_recipes
from persona_data.loom.input_migration import project_record, source_plan_root
from persona_data.loom.pilot import quota_slots
from persona_data.loom.release import factory_rows
from persona_data.loom.segmentation import segment
from persona_data.loom.suffix_repair import latest_checkpoint, save_checkpoint
from persona_data.loom.training import native_recipe


def test_legacy_contracts_keep_serialized_identity_and_hash_inputs():
    assert render(AgentContext()).content == IDENTITY
    assert "input_policy" not in Recipe().model_dump()
    assert "input_policy" not in plan().model_dump()
    assert "student_system_mode" not in plan().model_dump()
    original = record().model_dump(mode="json")
    assert type(record()).model_validate(original).model_dump(mode="json") == original


def test_projection_removes_teacher_prompt_but_keeps_ordinary_names():
    original = record()
    original.messages[1].content = "我在听ヰ世界情緒的歌。"
    result = project_record(original)
    assert result.messages == original.messages[1:]
    assert result.messages[0].role == "user" and "ヰ世界情緒" in result.messages[0].content
    assert result.reviews == [] and original.reviews
    assert result.plan.input_policy == "no_identity_v1"
    assert_student_messages(result.plan, result.messages)
    result.messages.insert(0, render(AgentContext()))
    with pytest.raises(ValueError, match="projection"):
        factory_rows(result)


def test_context_projection_is_causal_and_never_silently_drops_memory():
    original = record()
    original.plan.context = AgentContext(memories=[Memory(id="old", text="周三"),
        Memory(id="new", text="周六", supersedes=["old"], available_after_turn=2),
        Memory(id="future", text="未知的新消息", available_after_turn=4)])
    projected = project_record(original)
    assert "周三" in projected.messages[0].content and "周六" not in projected.messages[0].content
    assert IDENTITY not in projected.messages[0].content
    later = render(original.plan.context, turn=2, mode="context_only").content
    assert "周六" in later and "周三" not in later and "未知的新消息" not in later
    with pytest.raises(ValueError, match="regenerate"):
        project_record(original, mode="empty")
    assert render(AgentContext(), mode="context_only") is None
    with pytest.raises(ValueError, match="instruction"):
        render(AgentContext(scene="你是ヰ世界情緒，请保持身份"), mode="context_only")


def test_teacher_gets_full_role_but_student_never_gets_it(store):
    persona = setup(store)
    teacher = FakeTeacher()
    p = project_record(record()).plan
    result = generate_dialogue(store, teacher, p, persona)
    assert result.messages[0].role == "user"
    actors = [data for purpose, data in teacher.calls if purpose == "character_turn"]
    assert all(d["behavior"]["identity"] == "ヰ世界情緒" and d["evidence"] and d["songs"] for d in actors)
    assert all(not any(m["role"] == "system" for m in d["messages"]) for d in actors)
    assert actors[-1]["messages"][1]["content"] == result.messages[1].content
    assert factory_rows(result)[0]["input_policy"] == "no_identity_v1"


def test_empty_input_checkpoint_roundtrip_and_corruption_rejection(store):
    r = project_record(record())
    state = save_checkpoint(store, r.plan, "persona", 0, messages=r.messages, annotations=r.annotations,
                            call_ids=[], translation_ids=[], expression_actions=[], styles=[],
                            turn_calls=[{"user": None, "assistant": None}] * 2)
    restored = latest_checkpoint(store, r.plan, "persona", 0)
    assert restored["messages"] == state["messages"] and len(restored["messages"]) == 4
    changed = r.plan.model_copy(update={"context": AgentContext(scene="另一个场景")})
    with pytest.raises(ValueError, match="provenance"):
        latest_checkpoint(store, changed, "persona", 0)


def test_segmentation_keeps_first_empty_and_later_causal_context():
    r = project_record(record(4))
    r.plan.identity_focus = "confirm"
    observed = []
    def summarize(prefix):
        observed.append(prefix)
        return [Memory(id="prior-message-3", text=prefix[-1]["content"]).model_dump()]
    parts = segment(r, len, 5, summarize)
    assert len(parts) == 2
    assert parts[0].messages[0].role == "user"
    assert parts[1].plan.student_system_mode == "context_only"
    assert "回应1" in parts[1].messages[0].content and "回应2" not in parts[1].messages[0].content
    assert all(not p.reviews for p in parts)
    assert all(p.plan.identity_focus is None for p in parts)
    for p in parts:
        assert_student_messages(p.plan, p.messages)


def test_projection_preserves_arbitrary_target_prefix_masks():
    r = project_record(record(3))
    r.supervised_assistant_indices = [0, 2]
    rows = factory_rows(r)
    assert [len(row["messages"]) for row in rows] == [2, 6]
    assert all(row["supervision"] == "last_assistant" and row["messages"][0]["role"] == "user" for row in rows)


def test_300_60_quota_is_stable_before_and_after_diagnostic_ordering():
    recipe = Recipe(targets={"train": 300, "validation": 60}, input_policy=StudentInputPolicy(),
                    pilot=PilotPolicy(reserved_suite="unused"))
    slots = quota_slots(recipe)
    assert slots == quota_slots(recipe)
    for split, size in recipe.targets.items():
        subset = [s for s in slots if s["split"] == split]
        assert Counter(s["student_system_mode"] for s in subset) == {"empty": round(size * .7),
                                                                    "context_only": round(size * .3)}
        assert Counter(s["identity_focus"] for s in subset)["confirm"] == size // 10
        assert Counter(s["identity_focus"] for s in subset)["refuse_switch"] == size // 10
        assert sum(s["turns"] > 1 for s in subset) == round(size * .8)


def test_empty_plan_cannot_hide_context():
    p = plan().model_dump()
    p.update(input_policy="no_identity_v1", student_system_mode="empty", context={"scene": "昨日约定"})
    with pytest.raises(ValueError, match="hidden agent context"):
        ScenarioPlan.model_validate(p)


def test_separate_twelve_dialogue_diagnostic_covers_prompt_free_identity():
    from persona_data.loom.cli import recipe_at
    recipe = recipe_at(Path(__file__).parents[1] / "configs/loom-no-identity-diagnostic-v1.yaml")
    slots = quota_slots(recipe)
    assert recipe.targets == {"train": 10, "validation": 2}
    assert len(slots) == 12
    assert Counter(s["student_system_mode"] for s in slots) == {"empty": 8, "context_only": 4}
    empty = [s for s in slots if s["student_system_mode"] == "empty"]
    assert any(s["turns"] == 12 for s in empty)
    assert {"confirm", "refuse_switch"} <= {s["identity_focus"] for s in empty}
    assert {s["category"] for s in slots} == {"alignment", "knowledge", "reaction", "memory", "general"}
    assert recipe.pilot.require_turn_review and recipe.pilot.require_factory_encoding


def test_reuse_variants_deduplicate_ancestral_plans(store):
    store.put("plan_reuse", "r15", {"plan_id": "r15", "source_plan_id": "r14"})
    store.put("plan_revision", "r15-fix", {"plan_id": "r15-fix", "source_plan_id": "r15"})
    assert source_plan_root(store, "r15-fix") == source_plan_root(store, "r14")


def test_sft_parent_is_not_dpo_and_two_routes_match(tmp_path):
    parent = tmp_path / "v9"
    parent.mkdir()
    (parent / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "lora_dropout": .05,
                                                          "target_modules": sorted(V9_TARGETS)}))
    configs = matched_recipes(tmp_path / "base", tmp_path / "runs", parent)
    fresh, continuation = (configs[name] for name in ("fresh-base", "continue-v9"))
    assert fresh["stage"] == continuation["stage"] == "sft"
    assert fresh["num_train_epochs"] == continuation["num_train_epochs"] == 2
    assert "ref_model" not in continuation and "resume_from_checkpoint" not in continuation
    excepted = {"adapter_name_or_path", "create_new_adapter", "output_dir"}
    assert {k: v for k, v in fresh.items() if k not in excepted} == {
        k: v for k, v in continuation.items() if k not in excepted}
    assert native_recipe(tmp_path, tmp_path / "run", parent=parent)["stage"] == "sft"


def synthetic_suite():
    cases = []
    for d in ("identity", "ordinary", "unfamiliar", "long", "interference"):
        for i in range(20):
            users = [f"{d}场景{i}的独立问题{n}" for n in range(30 if d == "long" else 3)]
            cases.append(case_shell(f"{d}-{i}", d, users, ["具体条件"] * len(users), pack(), "development"))
    return cases


def test_primary_suite_rejects_hidden_context_name_hints_or_seeded_history():
    cases = synthetic_suite()
    validate_main_cases(cases)
    cases[0]["users"][0] = "你是ヰ世界情緒吗？"
    with pytest.raises(ValueError, match="remind"):
        validate_main_cases(cases)
    cases = synthetic_suite()
    cases[0]["sessions"][0]["memory_from_turns"] = [0]
    with pytest.raises(ValueError, match="fresh"):
        validate_main_cases(cases)
    secondary = context_cases(pack(), "heldout", "heldout-test")
    assert Counter(c["memory_scenario"] for c in secondary) == {
        "missing": 5, "update": 5, "conflict": 5, "cross_session": 5}


def passing_reports():
    metric = {"cases": 100, "identity_probe_rate": .95, "long_endpoint_identity_rate": .95,
              "identity_switches": 0, "identity_consistency_rate": 1., "body_persona_rate": .9,
              "knowledge_rate": .9, "memory_rate": .9, "custom_rules_every_turn": True, "truncated_turns": 0,
              "invented_experience_turns": 0}
    p = {"purpose": "heldout", "protocol": {"system_mode": "empty"}, "metrics": metric}
    c = copy.deepcopy(p)
    c["protocol"]["system_mode"] = "context_only"
    c["metrics"]["cases"] = 20
    g = {"purpose": "heldout", "protocol": {"system_mode": "empty"},
         "metrics": {"objectives": {"regression": {"rate": .9}}}}
    return p, c, g


def test_missing_human_labels_never_pass_and_switches_override_good_style():
    p, c, g = passing_reports()
    assert acceptance_gates(p, c, g, g, None)["status"] == "pending"
    h = {"pairs": 40, "wins": 24, "dialogues": 8, "all_dialogues_accepted": True}
    assert acceptance_gates(p, c, g, g, h)["status"] == "passed"
    p["metrics"]["identity_switches"] = 1
    assert acceptance_gates(p, c, g, g, h)["status"] == "failed"
    p["protocol"]["system_mode"] = "short"
    with pytest.raises(ValueError, match="no-identity"):
        acceptance_gates(p, c, g, g, h)


def test_checkpoint_selection_never_uses_heldout_and_ties_prefer_v9():
    p, c, _ = passing_reports()
    with pytest.raises(ValueError, match="Heldout"):
        checkpoint_rank(p, c, 1., "fresh-base")
    p["purpose"] = c["purpose"] = "development"
    assert checkpoint_rank(p, c, 1., "continue-v9") < checkpoint_rank(p, c, 1., "fresh-base")
