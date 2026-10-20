"""Synthetic fixtures exercise concurrency, causal repair and lossless prompts."""
import json
import threading
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_loom_generation_controls import Teacher as DialogueTeacher
from test_loom_pipeline import record, setup

from persona_data.loom.cli import recipe_at
from persona_data.loom.contracts import OptimizationPolicy, Recipe
from persona_data.loom.execution import ExecutionStopped, RequestGate, request_pause, run_workers
from persona_data.loom.generation import SimulatedUserReply, UserReply, generate_dialogue
from persona_data.loom.prompt_packing import MARKER, pack, render_prompt, unpack
from persona_data.loom.store import Store
from persona_data.loom.suffix_repair import (
    TURN_KEYS,
    EarlyCheckError,
    causal_feedback,
    choose_suffix,
    latest_checkpoint,
)
from persona_data.loom.teacher import Teacher
from persona_data.models import AdapterError, digest


def config():
    return recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r12.yaml")


def test_prompt_dedup_is_lossless_including_aliases_context_and_limits():
    e = {"id": "e1", "quote": "TEST 本人并未做过。", "source_sha256": "hash",
         "context_before": "问：做了吗？", "limits": ["愿望不等于经历"]}
    data = {"evidence": [e], "style_references": {"S01": e}, "fact_pool": [{**e, "id": "F01"}],
            "history": [{"role": "user", "content": "是已经发生的吗？"}], "attempt": 0}
    original = deepcopy(data)
    packed = pack(data)
    assert data == original and unpack(packed) == original
    assert len(packed["shared_objects"]) == 1
    assert packed["fact_pool"][0]["id"] == "F01" and packed["evidence"][0]["id"] == "e1"
    assert "愿望不等于经历" in json.dumps(packed, ensure_ascii=False)
    assert render_prompt("I", data) == "I" + MARKER + json.dumps(data, ensure_ascii=False, sort_keys=True)
    assert "optimization" not in Recipe().model_dump()


def test_static_prompt_prefix_survives_new_history_and_attempt():
    data = {"behavior": {"name": "TEST"}, "evidence": [], "attempt": 0, "messages": [{"role": "user", "content": "first"}]}
    first = render_prompt("I", data, "compact_v1")
    second = render_prompt("I", {**data, "messages": [*data["messages"], {"role": "assistant", "content": "next"}],
                                "attempt": 1}, "compact_v1")
    assert first[:first.index('"messages"')] == second[:second.index('"messages"')]
    assert first.index('"evidence"') < first.index('"messages"') < first.index('"attempt"')
    with pytest.raises(ValueError, match="Reserved"):
        pack({"context": {"$ref": "untrusted"}})


class Backend:
    config = SimpleNamespace(model="TEST", reasoning_effort="high")
    capacity_handler = None
    last_receipt = None

    def __init__(self, barrier=None):
        self.barrier = barrier
        self.active = self.peak = 0
        self.calls = []
        self.lock = threading.Lock()

    def generate(self, prompt, schema):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.calls.append(prompt)
            sequence = len(self.calls)
        if self.barrier and sequence <= self.barrier.parties:
            self.barrier.wait(timeout=3)
        time.sleep(.01)
        with self.lock:
            self.active -= 1
        return schema(content="TEST")


def test_dialogues_overlap_but_sqlite_factory_and_global_requests_are_bounded(tmp_path):
    owner = threading.get_ident()
    backend = Backend(threading.Barrier(2))
    with Store(tmp_path) as store:
        original = store.put
        def put(*args):
            assert threading.get_ident() == owner
            return original(*args)
        store.put = put
        def count(messages):
            assert threading.get_ident() == owner
            return len(messages)
        def work(proxy, teacher, plan, counter):
            for stage in ("character_turn", "independent_review"):
                teacher.call(stage, "TEST", {"plan": plan.id, "stage": stage}, UserReply)
                assert counter([plan.id]) == 1
            proxy.put("test", plan.id, {"id": plan.id})
            return {"status": "accepted"}
        plans = [SimpleNamespace(id=str(i), run_fingerprint="TEST") for i in range(4)]
        result = run_workers(store, Teacher(store, backend), config(), plans, count, work,
                             concurrency=3, max_inflight=2)
        assert result["processed_slots"] == 4 and result["selection_complete"]
        assert backend.peak == result["peak_inflight"] == 2
        assert len(store.objects("test")) == 4 and len(store.objects("request_completed")) == 8
        assert not result["dataset_complete"]


def test_shared_translation_stage_is_only_executed_once(tmp_path):
    backend = Backend()
    barrier = threading.Barrier(2)
    with Store(tmp_path) as store:
        def work(proxy, teacher, plan, counter):
            barrier.wait(timeout=3)
            teacher.call("translate", "TEST", {"same": True}, UserReply)
            return {"status": "accepted"}
        plans = [SimpleNamespace(id=str(i), run_fingerprint="TEST") for i in range(2)]
        run_workers(store, Teacher(store, backend), config(), plans, lambda _: 1, work)
        assert len(backend.calls) == len(store.objects("teacher_call")) == 1


def test_pause_drains_response_stops_admission_and_requires_explicit_resume(tmp_path):
    class PausingBackend(Backend):
        def generate(self, prompt, schema):
            request_pause(tmp_path, config().id, "TEST pause during active request")
            return super().generate(prompt, schema)
    with Store(tmp_path) as store:
        def work(proxy, teacher, plan, counter):
            teacher.call("character_turn", "TEST", {"plan": plan.id}, UserReply)
            proxy.put("checkpoint", plan.id, {"id": plan.id})
            teacher.call("user_turn", "TEST", {"later": True}, UserReply)
            return {"status": "accepted"}
        plans = [SimpleNamespace(id=str(i), run_fingerprint="TEST") for i in range(3)]
        result = run_workers(store, Teacher(store, PausingBackend()), config(), plans, lambda _: 1, work,
                             concurrency=1)
        assert result["paused"] and not result["selection_complete"] and result["processed_slots"] == 0
        assert len(store.objects("teacher_call")) == len(store.objects("checkpoint")) == 1
        assert not store.objects("attempt_outcome")
        with pytest.raises(ValueError, match="--resume"):
            run_workers(store, Teacher(store, Backend()), config(), plans, lambda _: 1, work)
        gate = RequestGate(tmp_path, config().id, resume=True)
        gate.check()


def test_transport_circuit_and_capacity_never_switch_model(tmp_path):
    gate = RequestGate(tmp_path, "TEST", failure_limit=2)
    gate.capacity(seconds=0)
    assert gate.current_limit == 1 and gate.capacity_events == 1
    for _ in range(2):
        with pytest.raises(AdapterError):
            with gate.request():
                raise AdapterError("transport", "TEST")
    assert gate.circuit_open
    with pytest.raises(ExecutionStopped):
        with gate.request():
            pytest.fail("No admission after circuit")


def test_interrupt_inside_owner_encoder_pauses_and_does_not_reuse_pending_response(tmp_path):
    barrier = threading.Barrier(2)
    calls = []
    with Store(tmp_path) as store:
        def count(messages):
            calls.append(messages)
            if len(calls) == 1:
                # The persistent encoder may have already received this request.
                raise KeyboardInterrupt
            pytest.fail("Interrupted encoder must not consume a stale response for another dialogue")
        def work(proxy, teacher, plan, counter):
            proxy.put("checkpoint", plan.id, {"id": plan.id})
            barrier.wait(timeout=3)
            try:
                counter([plan.id])
            finally:
                proxy.put("drained", plan.id, {"id": plan.id})
            return {"status": "accepted"}
        plans = [SimpleNamespace(id=str(i), run_fingerprint="TEST") for i in range(3)]
        try:
            result = run_workers(store, Teacher(store, Backend()), config(), plans, count, work)
        except KeyboardInterrupt:
            pytest.fail("Owner interrupt escaped instead of recording a resumable pause")
        assert result["paused"] and not result["selection_complete"]
        assert result["processed_slots"] == 0 and len(calls) == 1
        assert len(store.objects("checkpoint")) == len(store.objects("drained")) == 2
        assert not store.objects("attempt_outcome")
        with pytest.raises(ValueError, match="--resume"):
            RequestGate(tmp_path, config().id)
        fresh_counts = []
        def resumed_work(proxy, teacher, plan, counter):
            counter([plan.id])
            return {"status": "accepted"}
        resumed = run_workers(store, Teacher(store, Backend()), config(), plans,
                              fresh_counts.append, resumed_work, resume=True)
        assert resumed["selection_complete"] and len(fresh_counts) == 3


def test_coordinator_error_drains_workers_instead_of_deadlocking(tmp_path):
    backend = Backend(threading.Barrier(2))
    with Store(tmp_path) as store:
        def work(proxy, teacher, plan, counter):
            teacher.call("TEST", "TEST", {"plan": plan.id}, UserReply)
            proxy.put("checkpoint", plan.id, {"id": plan.id})
            return {"status": "accepted"}
        def broken_export():
            raise OSError("TEST export unavailable")
        plans = [SimpleNamespace(id=str(i), run_fingerprint="TEST") for i in range(2)]
        with pytest.raises(OSError, match="export unavailable"):
            run_workers(store, Teacher(store, backend), config(), plans, lambda _: 1, work,
                         on_completed=broken_export)
        assert len(store.objects("teacher_call")) == 2
        assert len(store.objects("execution_result")) == 1


@pytest.fixture
def source(tmp_path):
    with Store(tmp_path) as store:
        persona = setup(store)
        plan = record(4).plan
        plan.run_fingerprint = "TEST-run"
        yield store, persona, plan


class ChangingTeacher(DialogueTeacher):
    optimization = OptimizationPolicy()

    def call(self, purpose, instruction, data, schema):
        value, _, prompt = super().call(purpose, instruction, data, schema)
        if schema is SimulatedUserReply:
            value.content = f"TEST user-{data['attempt']}-{data['turn']} after: " + data["history"][-1]["content"]
        else:
            value.content = f"ヰヰ参加公开演出。TEST attempt-{data['attempt']}-turn-{len(data['messages']) // 2 - 1} ああ"
        return value, digest([purpose, data]), prompt


def reject(store, raw, bad=2, *, length=False):
    store.put("attempt_outcome", "TEST-rejected", {
        "plan_id": raw.plan.id, "run_fingerprint": raw.plan.run_fingerprint,
        "attempt": 0, "status": "rejected", "reasons": ["overlength_retry_more_concise"] if length else ["TEST"]})
    if length:
        return
    turns = [dict(assistant_index=i, **dict.fromkeys(TURN_KEYS, True), reasons=[]) for i in range(raw.plan.turns)]
    turns[bad]["responsive"] = False
    turns[-1]["reasons"] = ["TEST FUTURE_SECRET from discarded future user"]
    store.put("turn_review", raw.id, {"record_sha256": digest(raw.model_dump(mode="json")), "turns": turns})
    store.put("review_provenance", raw.id, {"deterministic_errors": []})


def test_suffix_keeps_triggering_user_regenerates_all_future_and_supervises_all(source):
    store, persona, plan = source
    original = generate_dialogue(store, ChangingTeacher(), plan, persona)
    reject(store, original)
    teacher = ChangingTeacher()
    result = generate_dialogue(store, teacher, plan, persona, attempt=1)
    assert result.messages[:6] == original.messages[:6]  # two complete turns + triggering user
    assert result.messages[6:] != original.messages[6:]
    assert [p for p, _ in teacher.calls] == ["character_turn", "user_turn", "character_turn"]
    user = next(d for p, d in teacher.calls if p == "user_turn")
    assert "attempt-1-turn-2" in user["history"][-1]["content"]
    assert all("FUTURE_SECRET" not in json.dumps(d) for _, d in teacher.calls)
    assert result.supervised_assistant_indices == [0, 1, 2, 3]
    assert result.lineage[-1].operation == "repair"
    proof = store.get("suffix_repair", result.id)
    assert proof["preserved_assistant_turns"] == 2 and proof["full_dialogue_review_required"]
    assert proof["prefix_basis"] == "all_review_dimensions_passed"
    assert not result.reviews and not store.objects("accepted")
    styles = [s for s in store.objects("actor_style") if s["call_id"] in result.generation_call_ids]
    assert len(styles) == 4  # preserved calls keep their producing attempt; no duplicate receipts


def test_repaired_prefix_must_pass_the_new_whole_dialogue_review(source):
    from test_loom_pilot import TurnTeacher

    from persona_data.loom.generation import review_dialogue
    store, persona, plan = source
    original = generate_dialogue(store, ChangingTeacher(), plan, persona)
    reject(store, original)
    repaired = generate_dialogue(store, ChangingTeacher(), plan, persona, attempt=1)
    # The new judge can reject a preserved reply; the earlier pass is not a waiver.
    reviewed = review_dialogue(store, TurnTeacher(reject_first=True), repaired)
    assert not reviewed.reviews[-1].accepted
    audit = store.get("turn_review", repaired.id)
    assert [v["assistant_index"] for v in audit["turns"]] == [0, 1, 2, 3]
    assert not audit["turns"][0]["factual_support"] and not store.objects("accepted")


def test_first_turn_failure_and_global_length_failure_rewrite_entire_dialogue(source):
    store, persona, plan = source
    original = generate_dialogue(store, ChangingTeacher(), plan, persona)
    reject(store, original, bad=0)
    teacher = ChangingTeacher()
    result = generate_dialogue(store, teacher, plan, persona, attempt=1)
    assert len(teacher.calls) == 2 * plan.turns - 1 and result.messages[1] == original.messages[1]
    assert store.get("suffix_repair", result.id)["preserved_assistant_turns"] == 0


def test_length_failure_does_not_preserve_overlong_prefix(source):
    store, persona, plan = source
    original = generate_dialogue(store, ChangingTeacher(), plan, persona)
    reject(store, original, length=True)
    assert choose_suffix(store, plan, digest(persona.model_dump(mode="json")), 1) is None
    teacher = ChangingTeacher()
    generate_dialogue(store, teacher, plan, persona, attempt=1)
    assert len(teacher.calls) == 2 * plan.turns - 1


def test_checkpoint_resume_skips_completed_turns_and_rejects_changed_persona(source):
    store, persona, plan = source
    class Interrupted(ChangingTeacher):
        def call(self, purpose, instruction, data, schema):
            if purpose == "user_turn" and data["turn"] == 2:
                raise ExecutionStopped("TEST interruption")
            return super().call(purpose, instruction, data, schema)
    with pytest.raises(ExecutionStopped):
        generate_dialogue(store, Interrupted(), plan, persona)
    assert not store.objects("generated")
    checkpoint = latest_checkpoint(store, plan, digest(persona.model_dump(mode="json")), 0)
    assert checkpoint["completed_assistant_turns"] == 2
    with pytest.raises(ValueError, match="Checkpoint provenance"):
        latest_checkpoint(store, plan, "different-persona", 0)
    teacher = ChangingTeacher()
    result = generate_dialogue(store, teacher, plan, persona)
    assert result.messages[:5] == [type(result.messages[0]).model_validate(m) for m in checkpoint["messages"]]
    assert [p for p, _ in teacher.calls] == ["user_turn", "character_turn"] * 2
    assert len(store.objects("generated")) == 1
    assert generate_dialogue(store, teacher, plan, persona) == result
    assert len(teacher.calls) == 4


def test_early_checks_stop_bad_reply_without_paying_for_the_remaining_turns(source):
    store, persona, plan = source
    class Bad(ChangingTeacher):
        def call(self, purpose, instruction, data, schema):
            reply, cid, prompt = super().call(purpose, instruction, data, schema)
            if purpose == "character_turn":
                reply.content = reply.content.replace("ヰヰ", "")
            return reply, cid, prompt
    teacher = Bad()
    with pytest.raises(EarlyCheckError) as failure:
        generate_dialogue(store, teacher, plan, persona)
    assert failure.value.turn == 0 and len(teacher.calls) == 1
    assert len(store.objects("dialogue_checkpoint")) == 1 and not store.objects("generated")


def test_old_future_reviewer_prose_never_becomes_actor_input():
    feedback = [{"attempt": 0, "failed_turns": [
        {"assistant_index": 0, "failed_dimensions": ["responsive"], "reasons": ["SECRET"]},
        {"assistant_index": 3, "failed_dimensions": ["continuity"], "reasons": ["FUTURE_SECRET"]}]}]
    safe = causal_feedback(feedback, 1)
    assert safe[0]["failed_turns"] == [{"assistant_index": 0, "failed_dimensions": ["responsive"]}]
    assert "SECRET" not in json.dumps(safe)


def test_optimized_max_new_reserves_logical_slots_and_resume_does_not_duplicate(tmp_path, monkeypatch):
    from test_loom_pilot import prepare_generation

    from persona_data.loom.generation import generate
    with Store(tmp_path) as store:
        recipe = config()
        prepare_generation(store, recipe, monkeypatch)
        teacher = SimpleNamespace(identity={})
        kwargs = dict(max_new=2, count_messages=lambda _: 100, concurrency=2)
        first = generate(store, teacher, recipe, "p1", **kwargs)
        assert first["accepted"] == first["processed_this_call"] == 2
        second = generate(store, teacher, recipe, "p1", **kwargs)
        assert second["accepted"] == 3 and second["processed_this_call"] == 1
        third = generate(store, teacher, recipe, "p1", **kwargs)
        assert third["processed_this_call"] == 0 and len(store.objects("attempt_outcome")) == 3
        assert not third["complete"]


def test_optimized_transport_failure_leaves_semantic_attempt_available(tmp_path, monkeypatch):
    from test_loom_pilot import prepare_generation

    from persona_data.loom import generation
    with Store(tmp_path) as store:
        recipe = config()
        prepare_generation(store, recipe, monkeypatch)
        def fail(*args):
            raise AdapterError("transport", "TEST unavailable")
        monkeypatch.setattr(generation, "generate_dialogue", fail)
        result = generation.generate(store, SimpleNamespace(identity={}), recipe, "p1", max_new=3,
                                     count_messages=lambda _: 100, concurrency=2)
        assert result["technical_circuit_open"] and result["technical_failures"] >= 5
        assert not store.objects("attempt_outcome")


def test_report_excludes_historical_calls_and_cache_hits_from_network_metrics(tmp_path):
    from persona_data.loom.performance import report
    recipe = config()
    with Store(tmp_path) as store:
        store.put("execution_start", "exec", {"id": "exec", "recipe_id": recipe.id})
        for cid, cached, duration in (("fresh", False, 10), ("cached", True, .1)):
            receipt = {"cache_hit": cached, "usage": [{"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 5}]}
            store.put("teacher_call", cid, {"purpose": "character_turn", "elapsed_seconds": duration,
                "prompt_characters": 60, "uncompressed_prompt_characters": 100, "backend_receipt": receipt})
            store.append_event("request_completed", {"execution_id": "exec", "call_id": cid,
                "purpose": "character_turn", "elapsed_seconds": duration, "queue_seconds": 2,
                "backend_receipt": receipt})
        store.put("teacher_call", "old", {"purpose": "character_turn", "elapsed_seconds": 999})
        metrics = report(store, recipe)["fresh_request_metrics"]["character_turn"]
        assert metrics["fresh_network_requests"] == metrics["backend_cache_hits"] == 1
        assert metrics["network_seconds"]["sum"] == 10 and metrics["cache_fraction"] == .4
        assert metrics["prompt_character_reduction_fraction"] == .4
    with Store(tmp_path, read_only=True) as reader:
        assert reader.get("teacher_call", "old")["elapsed_seconds"] == 999
        with pytest.raises(Exception, match="readonly"):
            reader.put("test", "forbidden", {})
