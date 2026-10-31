"""One bounded queue for planning and dialogue work; one SQLite/encoder owner."""
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy

from .contracts import PersonaSpec, ScenarioPlan
from .execution import Coordinator, ExecutionStopped, RequestGate, WorkerStore, request_pause
from .optimized_generation import generate_slot
from .pilot import progress, quota_slots, run_binding
from .planning_runner import run_planning
from .store import write_rows


def run_production_queue(store, teacher, recipe, persona_id, target, counter):
    persona = PersonaSpec.model_validate(store.get("persona", persona_id))
    binding = run_binding(store, recipe, persona, teacher)
    selected = quota_slots(recipe)[:target]
    ids = {s["id"] for s in selected}
    order = {s["id"]: i for i, s in enumerate(selected)}
    gate = RequestGate(store.root, recipe.id, 3, recipe.pilot.consecutive_failure_limit, resume=True)
    owner = Coordinator(store, counter)
    proxy = WorkerStore(owner)
    pending, attempted, fatal = {}, set(), None
    teacher.backend.capacity_handler = gate.capacity
    start = time.monotonic()

    def worker(kind, plan=None):
        local = copy(teacher)
        local.store, local.runtime = proxy, gate
        if kind == "planning":
            planned = {p["id"] for p in proxy.objects("plan")}
            return run_planning(proxy, local, recipe, 3, min(3, len(ids - planned)), persona_id)
        return generate_slot(proxy, local, recipe, persona, binding, plan,
                             lambda messages: owner.call("count_messages", messages))

    def export():
        rows = [r for r in store.objects("accepted") if r["plan"]["id"] in ids]
        write_rows(store.root / (recipe.id + "-accepted.jsonl"), rows)
        state = progress(store, recipe)
        print(f"loom production queue: {state['planned']} planned / {state['accepted']} qualified / {target} milestone", flush=True)

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="loom-production") as pool:
        while True:
            try:
                owner.pump(.02)
                for future in [f for f in pending if f.done()]:
                    kind, plan_id = pending.pop(future)
                    try:
                        result = future.result()
                        if kind == "planning" and (result.get("gaps") or result.get("technical_circuit_open")):
                            raise ValueError("Planning chunk incomplete: " + str(result))
                        if kind == "dialogue" and result.get("status") != "accepted":
                            raise ValueError("Dialogue exhausted or interrupted: " + plan_id + ":" + str(result))
                        export()
                    except BaseException as exc:
                        fatal = fatal or exc
                        gate.stop("production_worker_stopped")
                if not fatal:
                    gate.check()
                    plans = {p["id"]: p for p in store.objects("plan") if p["id"] in ids}
                    accepted = {r["plan"]["id"] for r in store.objects("accepted")}
                    ready = sorted(plans.keys() - accepted - attempted, key=order.get)
                    # At most six approved dialogues ahead. One planning task has
                    # an atomic prefix reservation; actor tasks cannot steal it.
                    if (ids - plans.keys() and len(pending) < 3 and len(ready) < 6
                            and not any(k == "planning" for k, _ in pending.values())):
                        pending[pool.submit(worker, "planning")] = ("planning", None)
                    for plan_id in ready:
                        if len(pending) >= 3:
                            break
                        attempted.add(plan_id)
                        pending[pool.submit(worker, "dialogue", ScenarioPlan.model_validate(plans[plan_id]))] = (
                            "dialogue", plan_id)
                    if not pending:
                        break
                elif not pending:
                    break
            except KeyboardInterrupt:
                request_pause(store.root, recipe.id, "keyboard interrupt; drain admitted requests")
                fatal = fatal or ExecutionStopped("user_pause")
                gate.stop("user_pause")
            except BaseException as exc:
                fatal = fatal or exc
                gate.stop("production_coordinator_stopped")
                if not pending:
                    break
    teacher.backend.capacity_handler = None
    export()
    receipt = {**gate.snapshot(), "target": target, "elapsed_seconds": time.monotonic() - start,
               "selected_plan_ids": sorted(ids), "attempted_plan_ids": sorted(attempted),
               "error": str(fatal) if fatal else None}
    store.put("production_queue", gate.id, receipt)
    if fatal:
        raise fatal
    return receipt
