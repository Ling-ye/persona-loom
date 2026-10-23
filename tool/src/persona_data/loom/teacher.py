"""Audited structured calls using the existing tool-disabled teacher backend."""
import time
from contextlib import nullcontext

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
        return {"model": self.backend.config.model, "effort": self.backend.config.reasoning_effort,
                "backend": "codex_cli", "external_tools": False}

    def call(self, purpose, instruction, data, schema):
        profile = getattr(self, "prompt_profile", "legacy_v1")
        prompt = render_prompt(instruction, data, profile)
        binding = {"purpose": purpose, "prompt": prompt, "schema": schema.model_json_schema(), **self.identity}
        if profile != "legacy_v1":
            binding.update(prompt_profile=profile, task_data_sha256=digest(data))
        call_id = digest(binding)
        runtime = getattr(self, "runtime", None)
        if runtime:
            runtime.check()

        def invoke():
            # Recover a call committed just before a process interruption.
            try:
                return self.store.get("teacher_call", call_id)["result"]
            except ValueError:
                pass
            with runtime.request() if runtime else nullcontext(0.0) as queued:
                started = time.monotonic()
                try:
                    result = self.backend.generate(prompt, schema)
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
            if runtime or profile != "legacy_v1":
                receipt.update(queue_seconds=queued, prompt_characters=len(prompt),
                               uncompressed_prompt_characters=len(render_prompt(instruction, data)),
                               backend_receipt=getattr(self.backend, "last_receipt", None))
            self.store.put("teacher_call", call_id, receipt)
            if runtime:
                self.store.append_event("request_completed", {
                    "execution_id": runtime.id, "call_id": call_id, "purpose": purpose,
                    "elapsed_seconds": duration, "queue_seconds": queued,
                    "backend_receipt": receipt["backend_receipt"], "at": now()})
            return payload(result)

        result = self.store.stage("teacher:" + purpose, binding, invoke)
        return schema.model_validate(result), call_id, digest(prompt)
