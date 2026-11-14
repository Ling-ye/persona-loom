"""Audited structured calls using the existing tool-disabled teacher backend."""
import time
from contextlib import nullcontext
from copy import copy

from ..models import digest, now
from .prompt_packing import render_prompt
from .store import payload


class Teacher:
    """Produces evidence-grounded demonstrations and independent review calls.

    The teacher sees the complete role pack. The student is the local model
    optimized on exported messages and assistant targets; it never receives
    this class's instructions, rubrics or reference material as chat input.
    """
    def __init__(self, store, backend):
        self.store, self.backend = store, backend

    @property
    def identity(self):
        if hasattr(self.backend, "identity"):
            return self.backend.identity
        identity = {"model": self.backend.config.model, "effort": self.backend.config.reasoning_effort,
                    "backend": "codex_cli", "external_tools": False}
        if getattr(self.backend.config, "service_tier", None):
            identity["service_tier"] = self.backend.config.service_tier
        if getattr(self, "efficiency", None):
            identity["efficiency_policy_sha256"] = digest(self.efficiency.model_dump(mode="json"))
        from ..worker_profile import profile_binding
        identity.update(profile_binding(self.backend.config))
        return identity

    def call(self, purpose, instruction, data, schema):
        profile = getattr(self, "prompt_profile", "legacy_v1")
        backend = self.backend
        policy = getattr(self, "efficiency", None)
        if policy:
            from .efficiency import project_data
            data = project_data(data, policy.expression_anchors)
            backend = copy(self.backend)
            backend.config = self.backend.config.model_copy(update={
                "reasoning_effort": policy.purpose_effort.get(purpose, "high")})
        prompt = render_prompt(instruction, data, profile)
        binding = {"purpose": purpose, "prompt": prompt, "schema": schema.model_json_schema(), **self.identity}
        if policy:
            binding["effort"] = backend.config.reasoning_effort
        if profile != "legacy_v1":
            binding.update(prompt_profile=profile, task_data_sha256=digest(data))
        call_id = digest(binding)
        runtime = getattr(self, "runtime", None)
        budget = getattr(self, "budget", None)
        if budget:
            budget.check()
        if runtime:
            runtime.check()

        def invoke():
            # Recover a call committed just before a process interruption.
            try:
                recovered = self.store.get("teacher_call", call_id)
                if (budget and policy.version == "character-efficiency/2"
                        and recovered.get("transport_ledger_id")):
                    budget.settle(recovered["transport_ledger_id"], recovered)
                return recovered["result"]
            except ValueError:
                pass
            if budget and policy.version == "character-efficiency/2":
                from .request_accounting import invoke as invoke_accounted
                return invoke_accounted(self, backend, budget, runtime, binding, call_id, purpose, prompt, schema)
            with runtime.request() if runtime else nullcontext(0.0) as queued:
                started = time.monotonic()
                try:
                    with budget.request(call_id, purpose, prompt) if budget else nullcontext():
                        result = backend.generate(prompt, schema)
                except Exception as exc:
                    if runtime:
                        self.store.append_event("request_failure", {
                            "execution_id": runtime.id, "call_id": call_id, "purpose": purpose,
                            "elapsed_seconds": time.monotonic() - started, "queue_seconds": queued,
                            "error_type": type(exc).__name__, "reason": str(exc)[:2000], "at": now()})
                    raise
                duration = time.monotonic() - started
            receipt = {**binding, "prompt_sha256": digest(prompt),
                       "elapsed_seconds": duration, "result": payload(result)}
            if hasattr(backend, "identity"):
                receipt["backend_receipt"] = getattr(backend, "last_receipt", None)
            if runtime or profile != "legacy_v1":
                receipt.update(queue_seconds=queued, prompt_characters=len(prompt),
                               uncompressed_prompt_characters=len(render_prompt(instruction, data)),
                               backend_receipt=getattr(backend, "last_receipt", None))
            self.store.put("teacher_call", call_id, receipt)
            if budget:
                budget.settle(call_id, receipt)
            if runtime:
                self.store.append_event("request_completed", {
                    "execution_id": runtime.id, "call_id": call_id, "purpose": purpose,
                    "elapsed_seconds": duration, "queue_seconds": queued,
                    "backend_receipt": receipt["backend_receipt"], "at": now()})
            return payload(result)

        result = self.store.stage("teacher:" + purpose, binding, invoke)
        return schema.model_validate(result), call_id, digest(prompt)
