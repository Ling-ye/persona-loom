"""v14 must preserve quality while reducing transport and audit overhead."""
from types import SimpleNamespace

import pytest

from persona_data.models import AdapterError, Generation, digest
from persona_data.loom.contracts import EfficiencyPolicy
from persona_data.loom.efficiency import UsageBudget, configure
from persona_data.loom.teacher import Teacher
from persona_data.loom.store import Store
from persona_data.structured_transport import valid_usage

from test_character_efficiency import efficient_recipe
from test_character_pipeline import FixtureTeacher
from test_character_voice import voice_store as voice_store, voice_plan


def recipe_v14():
    recipe = efficient_recipe()
    recipe.optimization.efficiency.version = "character-efficiency/2"
    return recipe


def test_profile_is_optional_and_part_of_actual_call_identity(tmp_path):
    assert "worker_profile" not in Generation().model_dump()
    from persona_data.worker_profile import profile_binding
    assert profile_binding(Generation()) == {}
    assert profile_binding(Generation(worker_profile="structured_v1"))["worker_instructions_sha256"]


@pytest.mark.parametrize("bad", [None, [], [{}], [{"input_tokens": 1}], [
    {"input_tokens": 1, "cached_input_tokens": 2, "output_tokens": 0}]])
def test_missing_or_invalid_usage_cannot_be_zero_cost(bad):
    assert not valid_usage(bad)


def test_physical_failure_retains_reservation_and_retry_has_its_own_cost(tmp_path):
    from persona_data.loom.generation import UserReply
    class Backend:
        config = Generation(reasoning_effort="high", worker_profile="structured_v1",
                            capacity_retries=2, capacity_retry_delay_seconds=0)
        calls = []
        last_receipt = None
        def generate(self, prompt, schema):
            self.calls.append(prompt)
            if len(self.calls) == 1:
                self.last_receipt = {"usage": None, "terminal": True, "capacity_error": True}
                raise AdapterError("teacher_unavailable", "Selected model is at capacity", True)
            self.last_receipt = {"usage": [{"input_tokens": 123, "cached_input_tokens": 20,
                                            "output_tokens": 4}], "terminal": True}
            return schema.model_validate({"content": "完成"})
    with Store(tmp_path / "store") as store:
        backend = Backend()
        teacher = Teacher(store, backend)
        configure(teacher, recipe_v14())
        teacher.call("user_turn", "instruction", {}, UserReply)
        assert len(backend.calls) == 2
        requests = list(teacher.budget.state["requests"].values())
        assert requests[0]["state"] == "usage_unknown" and requests[0]["terminal"]
        assert "input_tokens" not in requests[0]
        assert requests[1]["state"] == "completed" and requests[1]["input_tokens"] == 123
        assert teacher.budget.totals()["calls"] == 2
        assert teacher.budget.totals()["unsettled_calls"] == 1
        assert teacher.budget.totals()["input_tokens"] == requests[0]["reserved_input_tokens"] + 123
        teacher.call("user_turn", "instruction", {}, UserReply)
        assert len(backend.calls) == 2  # no duplicated remote call on resume/cache
        assert len(store.objects("transport_attempt")) == 1


def test_accounted_failure_can_resume_without_rewriting_prior_attempt(tmp_path):
    from persona_data.loom.request_accounting import close
    from persona_data.loom.execution import ExecutionStopped
    budget = UsageBudget(SimpleNamespace(root=tmp_path), recipe_v14(), "pilot")
    usage = {"usage": [{"input_tokens": 45, "cached_input_tokens": 0, "output_tokens": 3}]}
    with budget.request("request", "user_turn", "prompt") as row:
        close(budget, row["ledger_id"], {"backend_receipt": usage, "elapsed_seconds": .1},
              failure=AdapterError("teacher_unavailable", "capacity", True))
    assert budget.totals()["unsettled_calls"] == 0
    resumed = UsageBudget(SimpleNamespace(root=tmp_path), recipe_v14(), "pilot")
    with resumed.request("request", "user_turn", "prompt") as retry:
        assert retry["attempt"] == 1 and retry["ledger_id"] != row["ledger_id"]
        close(resumed, retry["ledger_id"], {"backend_receipt": usage, "elapsed_seconds": .1})
    assert resumed.totals()["input_tokens"] == 90
    assert resumed.state["requests"][row["ledger_id"]]["state"] == "failed_accounted"
    with pytest.raises(ExecutionStopped, match="nonretryable"):
        with resumed.request("request", "user_turn", "prompt"):
            pytest.fail("completed physical request must not run again")


def test_interrupted_attempt_is_not_automatically_retried(tmp_path):
    from persona_data.loom.execution import ExecutionStopped
    budget = UsageBudget(SimpleNamespace(root=tmp_path), recipe_v14(), "pilot")
    with budget.request("interrupted", "user_turn", "prompt"):
        pass
    resumed = UsageBudget(SimpleNamespace(root=tmp_path), recipe_v14(), "pilot")
    with pytest.raises(ExecutionStopped, match="unreconciled"):
        with resumed.request("interrupted", "user_turn", "prompt"):
            pytest.fail("interrupted remote request might still be running")


@pytest.mark.parametrize("failed", [
    "factual_support", "reaction_fit", "body_style", "continuity", "customization",
    "chinese_naturalness", "responsive", "memory_consistency",
    "facts", "relationship", "behavior", "memory", "expression"])
def test_full_wire_retains_every_negative_criterion(voice_store, failed):
    from persona_data.loom.contracts import PersonaSpec
    from persona_data.loom.generation import generate_dialogue, review_dialogue
    store, character = voice_store
    plan = voice_plan(store, character)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, FixtureTeacher(), plan, persona)
    class CompactTeacher:
        efficiency = EfficiencyPolicy(version="character-efficiency/2")
        identity = {"model": "fixture"}
        def call(self, purpose, instruction, data, schema):
            assert purpose == "character_full_audit_v2"
            assert "annotations" not in data and "delivery_choice" not in data
            ref = next(iter(data["style_references"]))
            legacy_keys = ["factual_support", "reaction_fit", "body_style", "continuity",
                "customization", "chinese_naturalness", "responsive", "memory_consistency"]
            turn = {k: True for k in legacy_keys}
            turn.update(assistant_index=0, reasons=["具体错误"], unsupported_claims=[],
                history_used=[0], continuity_explanation="回应实际当前用户。",
                style_comparison={"reference_id":ref,
                    "source_quote":data["style_references"][ref]["quote"],
                    "reply_quote":data["body_without_markers"][0],"comparison":"依原文判断。"})
            admission = {k:True for k in ["facts","relationship","behavior","memory","expression"]}
            admission.update(assistant_index=0,reason="逐项判断")
            if failed in turn:turn[failed]=False
            else:admission[failed]=False
            result = {"turns":[turn], "voice_assessment": {
                "decision":"neutral_task","relationship_fit":True,"cues":[],
                "generic_patterns":[],"rationale":"任务","functional_only":True},
                "admission":{"accepted":failed in turn,"reason":"任务","voice":"neutral_task",
                    "functional_only":True,"turns":[admission]},
                "needs_evidence":False,"evidence_gap":""}
            return schema.model_validate(result),"full-fixture","prompt"
    reviewed = review_dialogue(store, CompactTeacher(), record)
    assert not reviewed.reviews[-1].accepted
    assert not store.objects("unified_review")[0]["judgment"]["accepted"]
    mapped = {"facts": "factual_support", "relationship": "reaction_fit",
              "behavior": "reaction_fit", "memory": "memory_consistency", "expression": "body_style"}
    if failed in mapped:
        assert not store.get("turn_review", record.id)["turns"][0][mapped[failed]]
