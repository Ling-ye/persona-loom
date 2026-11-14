"""Bounded transport retries, separated from dialogue semantic attempts."""
import subprocess
import time

from pydantic import ValidationError

from ..models import AdapterError, digest
from .planning import plan as plan_step
from .store import write_json


def run_planning(store, teacher, recipe, batch_size, limit, persona_id, sleep=time.sleep):
    if not recipe.pilot:
        return plan_step(store, teacher, recipe, batch_size, limit, persona_id)

    def completed():
        return sum(p["id"].startswith(recipe.id + ":") for p in store.objects("plan"))

    target = min(sum(recipe.targets.values()), completed() + limit) if limit is not None else sum(recipe.targets.values())
    for retry in range(recipe.pilot.technical_retries + 1):
        remaining = target - completed()
        if remaining <= 0:
            return {"planned": completed(), "targets": recipe.targets, "complete": completed() == sum(recipe.targets.values()),
                    "technical_circuit_open": False, "gaps": []}
        try:
            return plan_step(store, teacher, recipe, batch_size, remaining, persona_id)
        except (AdapterError, OSError, subprocess.SubprocessError, ValidationError) as exc:
            failure = {"recipe_id": recipe.id, "stage": "planning", "retry": retry,
                       "sequence": len(store.objects("planning_technical_failure")),
                       "completed_plans": completed(), "requested_total_plans": target,
                       "teacher": teacher.identity, "error_type": type(exc).__name__, "reason": str(exc)}
            store.put("planning_technical_failure", digest(failure), failure)
            write_json(store.root / (recipe.id + "-last-planning-technical-failure.json"), failure)
            if retry == recipe.pilot.technical_retries or retry + 1 >= recipe.pilot.consecutive_failure_limit:
                return {"planned": completed(), "targets": recipe.targets, "complete": False,
                        "technical_circuit_open": True, "status": "planning_interrupted",
                        "reason": str(exc), "gaps": [{"kind": "teacher_technical_failure", "remaining": target - completed()}]}
            delay = min(60, 15 * 2 ** retry)
            print(f"loom planning: technical retry {retry + 1}; saved={completed()}; wait={delay}s", flush=True)
            sleep(delay)
