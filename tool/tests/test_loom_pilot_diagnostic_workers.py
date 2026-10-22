"""Independent diagnostic cases share the bounded, resumable teacher executor."""
import threading
import time
from types import SimpleNamespace

import pytest

from persona_data.loom.pilot_development import ScriptVerdict, bounded_call, parallel_diagnostic
from persona_data.loom.store import Store
from persona_data.loom.teacher import Teacher


def test_parallel_diagnostic_caches_calls_and_keeps_sqlite_on_its_owner(tmp_path):
    class Backend:
        config = SimpleNamespace(model="TEST", reasoning_effort="high")
        active = peak = calls = 0
        guard = threading.Lock()

        def generate(self, prompt, schema):
            with self.guard:
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.calls += 1
            time.sleep(.02)
            with self.guard:
                self.active -= 1
            return schema(accepted=True, no_assumed_model_answers=True, faithful_goal_and_facts=True, reasons=["TEST"])

    def operation(store, teacher, item):
        result, call, _ = bounded_call(store, teacher, "TEST", "TEST", item, ScriptVerdict)
        return {"accepted": result.accepted, "call": call}

    with Store(tmp_path / "store") as store:
        backend = Backend()
        teacher = Teacher(store, backend)
        items = [{"id": str(i)} for i in range(6)]
        first, _ = parallel_diagnostic(store, teacher, {"TEST": 1}, items, operation)
        second, _ = parallel_diagnostic(store, teacher, {"TEST": 1}, items, operation)
        assert first == second and backend.calls == 6 and backend.peak == 2
        assert all(r["backend_receipt"] is None for r in store.objects("teacher_call"))
        assert all(r["prompt_profile"] == "compact_v1" for r in store.objects("teacher_call"))


def test_completed_call_survives_failure_before_case_is_accepted(tmp_path):
    class Backend:
        config = SimpleNamespace(model="TEST", reasoning_effort="high")
        calls = 0

        def generate(self, prompt, schema):
            self.calls += 1
            return schema(accepted=True, no_assumed_model_answers=True, faithful_goal_and_facts=True, reasons=["TEST"])

    fail = True

    def operation(store, teacher, item):
        result, _, _ = bounded_call(store, teacher, "TEST", "TEST", item, ScriptVerdict)
        if fail:
            raise RuntimeError("TEST interruption after persisted teacher call")
        return result.model_dump()

    with Store(tmp_path / "store") as store:
        backend = Backend()
        teacher = Teacher(store, backend)
        with pytest.raises(RuntimeError, match="interruption"):
            parallel_diagnostic(store, teacher, {"TEST": 2}, [{"id": "1"}], operation)
        fail = False
        results, _ = parallel_diagnostic(store, teacher, {"TEST": 2}, [{"id": "1"}], operation)
        assert backend.calls == 1 and results[0]["accepted"]
