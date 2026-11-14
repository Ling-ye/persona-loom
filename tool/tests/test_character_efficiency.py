"""Efficiency must preserve causality, admission, quota and cost boundaries."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from test_character_pipeline import FixtureTeacher
from test_character_production import production_recipe
from test_character_voice import voice_plan
from test_character_voice import voice_store as voice_store

from persona_data.loom.contracts import EfficiencyPolicy, OptimizationPolicy, PersonaSpec, Recipe
from persona_data.loom.efficiency import UsageBudget, project_data
from persona_data.loom.execution import ExecutionStopped, request_pause
from persona_data.loom.generation import generate_dialogue, review_dialogue
from persona_data.loom.pilot import quota_slots
from persona_data.models import digest


def efficient_recipe():
    raw = production_recipe().model_dump(mode="json")
    raw["targets"] = {"train": 100, "validation": 20}
    raw["production"]["version"] = "character-production/3"
    raw["optimization"]["efficiency"] = {}
    return Recipe.model_validate(raw)


def test_120_exact_quotas_and_fresh_pilot_coverage():
    recipe = efficient_recipe()
    slots = quota_slots(recipe)
    assert len(slots) == 120
    for split, count in recipe.targets.items():
        rows = [s for s in slots if s["split"] == split]
        assert Counter(s["category"] for s in rows) == {k: count * v for k, v in recipe.token_mixture.items()}
        assert Counter(s["scene_mode"] for s in rows) == {"daily": count * .4, "task": count * .4, "knowledge": count * .2}
        assert Counter("1" if s["turns"] == 1 else "2-6" if s["turns"] < 7 else "7-12" for s in rows) == {
            "1": count * .2, "2-6": count * .6, "7-12": count * .2}
        assert all(s["turns"] >= 2 for s in rows if s["category"] == "memory")
    assert {s["split"] for s in slots[:12]} == {"train", "validation"}
    assert {s["category"] for s in slots[:12]} == set(recipe.token_mixture)
    assert any(s["turns"] == 12 for s in slots[:12])
    assert any(s["interlocutor"] == "stranger" for s in slots[:12])


def test_absent_efficiency_does_not_change_legacy_serialization():
    assert OptimizationPolicy().model_dump() == {
        "prompt_profile": "compact_v1", "suffix_repair": True, "early_checks": True}
    assert production_recipe().model_dump()["targets"] == {"train": 300, "validation": 60}


def test_projection_preserves_quotes_context_and_history():
    refs = {f"S{i}": {"id": str(i), "quote": "精确原文" + str(i), "source_sha256": "sha",
            "speaker": "阿米娅", "context_before": "另一位说话人的原文", "context_after": "完整限制",
            "split": "train", "lineage": [{"irrelevant_import_index": i}]} for i in range(25)}
    data = {"messages": [{"role": "user", "content": "当前实际问题"}], "style_references": refs,
            "voice_guidance": [{"id": str(i), "when": "情境", "guidance": "反应", "reference_ids": [f"S{i}"]}
                               for i in range(25)]}
    result = project_data(data)
    assert len(result["style_references"]) == 4
    assert result["messages"] == data["messages"]
    assert len(result["voice_guidance"]) == 25
    for key, item in result["style_references"].items():
        for field in ("quote", "source_sha256", "speaker", "context_before", "context_after", "split"):
            assert item[field] == refs[key][field]
    assert len(data["style_references"]) == 25


def test_budget_reservation_is_atomic_and_survives_resume(tmp_path):
    recipe = efficient_recipe()
    recipe.optimization.efficiency.pilot_calls = 2
    budget = UsageBudget(SimpleNamespace(root=tmp_path), recipe, "pilot")
    def invoke(index):
        try:
            with budget.request(str(index), "pilot_plan", "prompt"):
                budget.settle(str(index), {"elapsed_seconds": .1, "backend_receipt": {
                    "usage": [{"input_tokens": 123, "cached_input_tokens": 20, "output_tokens": 4}]}})
            return True
        except ExecutionStopped:
            return False
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(invoke, range(3))) == 2
    resumed = UsageBudget(SimpleNamespace(root=tmp_path), recipe, "pilot")
    assert resumed.totals()["input_tokens"] == 246
    assert resumed.totals()["cached_input_tokens"] == 40
    with pytest.raises(ExecutionStopped, match="budget_admission"):
        with resumed.request("fourth", "user_turn", "prompt"):
            pytest.fail("budget overrun")


def test_planning_obeys_pause_and_unknown_calls_are_not_free(tmp_path):
    recipe = efficient_recipe()
    budget = UsageBudget(SimpleNamespace(root=tmp_path), recipe, "pilot")
    with budget.request("interrupted", "pilot_plan", "prompt"):
        pass
    resumed = UsageBudget(SimpleNamespace(root=tmp_path), recipe, "pilot")
    assert resumed.totals()["unsettled_calls"] == 1
    assert resumed.totals()["input_tokens"] > 0
    with pytest.raises(ExecutionStopped, match="unreconciled"):
        with resumed.request("interrupted", "pilot_plan", "prompt"):
            pytest.fail("duplicate unknown call")
    request_pause(tmp_path, recipe.id)
    with pytest.raises(ExecutionStopped, match="user_pause"):
        with resumed.request("next", "pilot_plan", "prompt"):
            pytest.fail("paused planning")


def test_inline_turn_has_only_actual_prefix_and_no_metadata_in_student(voice_store):
    store, character = voice_store
    plan = voice_plan(store, character).model_copy(update={"turns": 2, "development": ["FUTURE_SENTINEL"]})
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    class InlineTeacher(FixtureTeacher):
        efficiency = EfficiencyPolicy()
        def call(self, purpose, instruction, data, schema):
            if purpose != "character_inline_v1":
                return super().call(purpose, instruction, data, schema)
            self.calls.append((purpose, instruction, data))
            assert "FUTURE_SENTINEL" not in str(data)
            assert "possible_changes" not in data
            reference = next(iter(data["style_references"]))
            value = {"delivery": {"mode": "functional", "reference_ids": [reference], "personal_stake": "",
                "speaking_move": "TEACHER_ONLY", "repair_diagnosis": "", "response_obligations": [{
                    "user_quote": data["messages"][-1]["content"], "handling": "task_result", "instruction": "回应当前事项"}]},
                "reply": {"content": "博士，这一项由我来做。", "public_claims": [], "lyric_song_id": None,
                    "lyric_text": None, "traits": [], "distinctive_trait": None,
                    "style_reference_id": reference, "expression_action": "承担当前任务"}}
            return schema.model_validate(value), digest(data), "prompt"
    teacher = InlineTeacher()
    record = generate_dialogue(store, teacher, plan, persona)
    actor_inputs = [d for p, _, d in teacher.calls if p == "character_inline_v1"]
    assert [len(d["messages"]) for d in actor_inputs] == [1, 3]
    assert "TEACHER_ONLY" not in str([m.model_dump() for m in record.messages])
    assert len(record.generation_call_ids) == 3
    assert record.supervised_assistant_indices == [0, 1]


@pytest.mark.parametrize("failed", ["responsive", "chinese_naturalness", "facts", "relationship", "memory"])
def test_unified_audit_cannot_drop_old_or_new_negative_findings(voice_store, failed):
    store, character = voice_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, FixtureTeacher(), plan, persona)
    class UnifiedTeacher:
        efficiency = EfficiencyPolicy()
        identity = {"model": "fixture"}
        def call(self, purpose, instruction, data, schema):
            assert purpose == "character_unified_audit_v1"
            assert all(k not in data for k in ("delivery_choice", "previous_attempt_feedback", "annotations"))
            reference = next(iter(data["style_references"]))
            turn = dict(factual_support=True, reaction_fit=True, body_style=True, continuity=True,
                customization=True, chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[],
                assistant_index=0, memory_consistency=True, history_used=[0], continuity_explanation="当前实际任务。",
                style_comparison=dict(reference_id=reference, source_quote=data["style_references"][reference]["quote"],
                                      reply_quote=data["body_without_markers"][0], comparison="有据。"))
            admission = dict(assistant_index=0, facts=True, relationship=True, behavior=True, memory=True,
                             expression=True, reason="具体错误")
            if failed in turn:
                turn[failed] = False
                turn["reasons"] = [failed]
            else:
                admission[failed] = False
            result = {"turns": [turn], "voice_assessment": {"decision": "neutral_task", "relationship_fit": True,
                "cues": [], "generic_patterns": [], "rationale": "纯任务", "functional_only": True},
                "admission": {"accepted": failed in turn, "reason": "逐项判断", "voice": "neutral_task",
                    "functional_only": True, "turns": [admission]}, "needs_evidence": False, "evidence_gap": ""}
            return schema.model_validate(result), "unified-fixture", "prompt"
    reviewed = review_dialogue(store, UnifiedTeacher(), record)
    assert not reviewed.reviews[-1].accepted
    assert not store.objects("unified_review")[0]["judgment"]["accepted"]


def test_planning_can_continue_while_dialogue_is_running(tmp_path, monkeypatch):
    import threading

    from persona_data.loom import efficient_execution as execution
    from persona_data.loom.store import Store
    recipe = efficient_recipe()
    slots = [{"id": "slot-" + str(i)} for i in range(4)]
    actor_started, planning_overlapped = threading.Event(), threading.Event()
    monkeypatch.setattr(execution, "quota_slots", lambda recipe: slots)
    monkeypatch.setattr(execution, "run_binding", lambda *a: {"id": "binding"})
    monkeypatch.setattr(execution, "PersonaSpec", SimpleNamespace(model_validate=lambda value: value))
    monkeypatch.setattr(execution, "ScenarioPlan", SimpleNamespace(model_validate=lambda value: SimpleNamespace(**value)))
    monkeypatch.setattr(execution, "progress", lambda s, r: {"planned": len(s.objects("plan")), "accepted": len(s.objects("accepted"))})
    def plan(store, teacher, recipe, batch, limit, persona):
        existing = store.objects("plan")
        if existing:
            assert actor_started.wait(2), "planner blocked all actor work"
            planning_overlapped.set()
        for item in slots[len(existing):len(existing) + limit]:
            store.put("plan", item["id"], item)
        return {"gaps": []}
    def actor(store, teacher, recipe, persona, binding, plan, counter):
        actor_started.set()
        assert planning_overlapped.wait(2), "no pipeline overlap"
        assert counter([]) == 0
        store.put("accepted", plan.id, {"plan": {"id": plan.id}})
        return {"status": "accepted"}
    monkeypatch.setattr(execution, "run_planning", plan)
    monkeypatch.setattr(execution, "generate_slot", actor)
    with Store(tmp_path / "queue") as store:
        store.put("persona", "persona", {})
        teacher = SimpleNamespace(backend=SimpleNamespace(capacity_handler=None))
        result = execution.run_production_queue(store, teacher, recipe, "persona", 4, lambda m: 0)
        assert not result["error"] and len(store.objects("accepted")) == 4
        assert planning_overlapped.is_set()


def test_purpose_routing_keeps_backend_config_and_cache_separate(tmp_path):
    from persona_data.loom.generation import UserReply
    from persona_data.loom.store import Store
    from persona_data.loom.teacher import Teacher
    from persona_data.models import Generation
    class Backend:
        config = Generation(reasoning_effort="high")
        calls = []
        last_receipt = None
        def generate(self, prompt, schema):
            self.calls.append(self.config.reasoning_effort)
            return schema.model_validate({"content": "已完成"})
    with Store(tmp_path / "routing") as store:
        backend = Backend()
        teacher = Teacher(store, backend)
        teacher.efficiency = EfficiencyPolicy()
        teacher.prompt_profile = "compact_v1"
        _, low, _ = teacher.call("user_turn", "instruction", {"messages": []}, UserReply)
        _, high, _ = teacher.call("character_inline_v1", "instruction", {"messages": []}, UserReply)
        teacher.call("user_turn", "instruction", {"messages": []}, UserReply)
        assert low != high and backend.calls == ["low", "high"]
        assert backend.config.reasoning_effort == "high"
        assert {r["effort"] for r in store.objects("teacher_call")} == {"low", "high"}


def test_batch_fit_repairs_only_the_failed_plan(tmp_path, monkeypatch):
    from pathlib import Path

    from test_loom_pipeline import setup

    from persona_data.loom import pilot, planning
    from persona_data.loom.cli import recipe_at
    from persona_data.loom.store import Store
    recipe = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2.yaml")
    with Store(tmp_path / "batch") as store:
        setup(store)
        store.put("song", "s2", {"work_id": "s2", "full_text": "TEST", "title": "TEST"})
        evidence = store.get("evidence", "e1")
        slots = [{"id": recipe.id + f":train:{i:04d}", "split": "train", "category": "reaction",
                  "family": "TEST", "turns": 1, "history_skill": "补充信息", "natural": True,
                  "primary": evidence, "fact_pool": [evidence], "interaction": {"id": "i1"}} for i in range(3)]
        monkeypatch.setattr(pilot, "preflight", lambda *a: {"ready": True})
        monkeypatch.setattr(pilot, "run_binding", lambda *a: {"id": "run"})
        monkeypatch.setattr(pilot, "evidence_slots", lambda *a: (slots, [], []))
        calls = []
        class BatchTeacher:
            efficiency = EfficiencyPolicy()
            def call(self, purpose, instruction, data, schema):
                calls.append((purpose, data))
                if purpose == "pilot_plan":
                    rows = [dict(slot_id=s["id"], user_goal="分享", opening="刚发生了一件小事" + str(i),
                        user_background="", emotional_cues="", development=[], ending="", context={},
                        fact_ids=["F01"], evidence_fit="仅用有据细节") for i, s in enumerate(slots)]
                    value = {"plans": rows}
                elif purpose == "pilot_plan_fit_batch":
                    assert len(data["candidates"]) == 3
                    value = {"fits": [dict(slot_id=c["slot_id"], evidence_fit=True, distinct_situation=i != 1,
                        user_role_integrity=True, category_fit=True, history_skill_fit=True,
                        reason="重复" if i == 1 else "合格") for i, c in enumerate(data["candidates"])]}
                elif purpose == "pilot_plan_repair":
                    assert data["slot"]["id"] == slots[1]["id"]
                    value = {**data["rejected"], "opening": "我刚听到了一个新消息"}
                elif purpose == "pilot_plan_fit":
                    value = dict(evidence_fit=True, distinct_situation=True, user_role_integrity=True,
                                 category_fit=True, history_skill_fit=True, reason="合格")
                else:
                    raise AssertionError(purpose)
                return schema.model_validate(value), digest([purpose, data]), "prompt"
        result = planning.plan_pilot(store, BatchTeacher(), recipe, 3, 3, "p1")
        assert result["planned"] == 3 and not result["gaps"]
        assert [p for p, _ in calls] == ["pilot_plan", "pilot_plan_fit_batch", "pilot_plan_repair", "pilot_plan_fit"]
        assert len(store.objects("plan_rejection")) == 1


def test_eight_anchor_budget_covers_each_direction_without_changing_legacy_default():
    from persona_data.loom.contracts import EfficiencyPolicy
    refs = {f"S{f}-{i}": {"id":f"e{f}-{i}", "quote":"精确原文" + str(f) + str(i),
             "source_sha256":"sha", "speaker":"阿米娅", "split":"train", "context_before":"语境"}
            for f in range(8) for i in range(3)}
    guides = [{"id":str(f), "when":"共同试玩" if f < 4 else "日常接话",
               "guidance":"反应选择", "reference_ids":[f"S{f}-{i}" for i in range(3)]}
              for f in range(8)]
    data = {"messages":[{"role":"user","content":"共同试玩"}],
            "style_references":refs,"voice_guidance":guides}
    assert EfficiencyPolicy().expression_anchors == 4
    assert EfficiencyPolicy(expression_anchors=8).expression_anchors == 8
    old = project_data(data)
    assert len(old["style_references"]) == 4
    result = project_data(data,8)
    assert len(result["style_references"]) == 8
    assert all(f["reference_ids"] for f in result["voice_guidance"])
    assert result["messages"] == data["messages"]
    assert len(data["style_references"]) == 24
    for key, value in result["style_references"].items():
        assert value["quote"] == refs[key]["quote"]
        assert value["source_sha256"] == refs[key]["source_sha256"]

def test_unmapped_primary_cannot_displace_expanded_facet_coverage():
    # Real r5 failure: a highly relevant neutral primary source consumed one of
    # eight slots, so an actor and its reviewers saw an unsupported voice facet.
    refs = {"PRIMARY": {"id": "primary", "quote": "准确核对这条报告",
                        "source_sha256": "source-p", "speaker": "阿米娅",
                        "split": "train", "context_before": "准确核对这条报告"}}
    refs.update({f"S{f}": {"id": f"e{f}", "quote": f"精确原文{f}",
                          "source_sha256": f"sha{f}", "speaker": "阿米娅",
                          "split": "train", "context_before": f"完整语境{f}",
                          "context_after": "后续原文"} for f in range(8)})
    guides = [{"id": str(f), "guidance": "说话姿态", "reference_ids": [f"S{f}"]}
              for f in range(8)]
    data = {"messages": [{"role": "user", "content": "准确核对这条报告"}],
            "evidence": [{"id": "fact", "quote": "事实原文", "source_sha256": "sha",
                          "split": "train", "uses": ["fact"]}],
            "style_references": refs, "voice_guidance": guides,
            "previous_attempt_feedback": []}
    legacy = project_data(data)
    assert list(legacy["style_references"]) == ["PRIMARY", "S0", "S1", "S2"]
    result = project_data(data, 8)
    assert len(result["style_references"]) == 8
    assert all(g["reference_ids"] for g in result["voice_guidance"])
    assert "PRIMARY" not in result["style_references"]
    assert result["messages"] == data["messages"]
    assert result["evidence"] == data["evidence"]
    for key, source in result["style_references"].items():
        assert source == refs[key]
    assert project_data(result, 8) == result
    assert len(data["style_references"]) == 9


def test_expanded_facet_sampling_fills_spare_capacity_with_neutral_sources():
    refs = {k: {"id": k, "quote": k, "source_sha256": k}
            for k in ["primary", "shared", "extra"]}
    guides = [{"id": "a", "reference_ids": ["shared"]},
              {"id": "b", "reference_ids": ["shared"]},
              {"id": "unavailable", "reference_ids": ["missing"]}]
    result = project_data({"style_references": refs, "voice_guidance": guides}, 8)
    assert set(result["style_references"]) == set(refs)
    assert result["voice_guidance"][-1]["reference_ids"] == []
