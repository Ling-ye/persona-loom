"""Durable physical-attempt accounting; unreported failure usage stays reserved."""
from contextlib import contextmanager

from ..models import now
from ..structured_transport import valid_usage
from .execution import ExecutionStopped


@contextmanager
def reserve(budget, call_id, purpose, prompt):
    budget.check()
    with budget.semaphore:
        with budget.lock:
            budget.check()
            attempts = [(key, row) for key, row in budget.state["requests"].items()
                        if row.get("call_id") == call_id]
            if any(not row.get("terminal", False) for _, row in attempts):
                raise ExecutionStopped("unreconciled_request:" + call_id)
            if len(attempts) >= 3:
                raise ExecutionStopped("technical_retry_exhausted:" + call_id)
            if attempts and not attempts[-1][1].get("retryable", False):
                raise ExecutionStopped("nonretryable_request:" + call_id)
            reservation = 14000 + len(prompt.encode("utf-8"))
            limits = ((budget.policy.pilot_calls, budget.policy.pilot_input_tokens)
                      if budget.phase == "pilot" else (budget.policy.total_calls, budget.policy.total_input_tokens))
            if budget.phase == "regression":
                limits = (8, 250000)
            totals = budget.totals(budget.phase if budget.phase in {"pilot", "regression"} else None)
            if totals["calls"] + 1 > limits[0] or totals["input_tokens"] + reservation > limits[1]:
                budget.state["stopped_reason"] = "budget_admission_limit"
                budget.save()
                raise ExecutionStopped("budget_admission_limit")
            key = call_id + ":transport:" + str(len(attempts))
            row = {"ledger_id": key, "call_id": call_id, "attempt": len(attempts),
                   "phase": budget.phase, "purpose": purpose, "state": "reserved",
                   "terminal": False, "at": now(), "reserved_input_tokens": reservation}
            budget.state["requests"][key] = row
            budget.save()
        yield row


def close(budget, ledger_id, receipt, *, failure=None):
    with budget.lock:
        row = budget.state["requests"][ledger_id]
        backend = receipt.get("backend_receipt") or {}
        usage = backend.get("usage")
        if valid_usage(usage):
            for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
                row[key] = sum(x[key] for x in usage)
            row["state"] = "failed_accounted" if failure else "completed"
        elif backend.get("cache_hit") and failure is None:
            row.update(input_tokens=0, cached_input_tokens=0, output_tokens=0, state="completed")
        else:
            row["state"] = "usage_unknown"
        row.update(terminal=True, retryable=bool(failure and getattr(failure, "retryable", False)),
                   elapsed_seconds=receipt["elapsed_seconds"], backend_receipt=backend,
                   completed_at=now())
        if failure:
            row["failure"] = {"type": type(failure).__name__, "code": getattr(failure, "code", None),
                              "reason": str(failure)[:2000]}
        budget.save()


def invoke(teacher, backend, budget, runtime, binding, call_id, purpose, prompt, schema):
    import time
    from contextlib import nullcontext
    from ..models import AdapterError, digest
    from .store import payload

    # Retry at the physical request boundary, never by rerunning a whole dialogue.
    for attempt in range(backend.config.capacity_retries + 1):
        row = None
        queued = 0.0
        started = time.monotonic()
        try:
            with runtime.request() if runtime else nullcontext(0.0) as queued:
                started = time.monotonic()
                try:
                    with budget.request(call_id, purpose, prompt) as row:
                        result = backend.generate(prompt, schema)
                except Exception as exc:
                    duration = time.monotonic() - started
                    receipt = {"elapsed_seconds": duration,
                               "backend_receipt": getattr(backend, "last_receipt", None)}
                    if row is not None:
                        close(budget, row["ledger_id"], receipt, failure=exc)
                        teacher.store.append_event("transport_attempt", {
                            "call_id": call_id, "ledger_id": row["ledger_id"], "purpose": purpose,
                            "state": row["state"], "failure": row.get("failure"),
                            "backend_receipt": receipt["backend_receipt"], "at": now()})
                    if runtime:
                        teacher.store.append_event("request_failure", {
                            "execution_id": runtime.id, "call_id": call_id,
                            "ledger_id": row["ledger_id"] if row else None, "purpose": purpose,
                            "elapsed_seconds": duration, "queue_seconds": queued,
                            "error_type": type(exc).__name__, "reason": str(exc)[:2000], "at": now()})
                    raise
                duration = time.monotonic() - started
            receipt = {**binding, "prompt_sha256": digest(prompt), "elapsed_seconds": duration,
                       "queue_seconds": queued, "prompt_characters": len(prompt),
                       "transport_ledger_id": row["ledger_id"], "result": payload(result),
                       "backend_receipt": getattr(backend, "last_receipt", None)}
            teacher.store.put("teacher_call", call_id, receipt)
            close(budget, row["ledger_id"], receipt)
            if runtime:
                teacher.store.append_event("request_completed", {
                    "execution_id": runtime.id, "call_id": call_id, "purpose": purpose,
                    "elapsed_seconds": duration, "queue_seconds": queued,
                    "backend_receipt": receipt["backend_receipt"], "at": now()})
            return payload(result)
        except AdapterError as exc:
            if not exc.retryable or attempt >= backend.config.capacity_retries:
                raise
            deadline = time.monotonic() + min(30, backend.config.capacity_retry_delay_seconds * (attempt + 1))
            while time.monotonic() < deadline:
                budget.check()
                if runtime:
                    runtime.check()
                time.sleep(min(.1, max(0, deadline - time.monotonic())))
    raise AssertionError("unreachable retry loop")
