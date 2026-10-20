"""Bounded dialogue workers with one SQLite/Factory owner and durable pause."""
from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from uuid import uuid4

from ..models import digest, now
from .store import payload, write_json


class ExecutionStopped(Exception):
    """A pause or transport circuit stops admission, not a quality rejection."""


def control_path(root, recipe_id):
    return Path(root) / "execution" / (digest(recipe_id) + "-control.json")


def request_pause(root, recipe_id, reason="user request"):
    value = {"recipe_id": recipe_id, "paused": True, "reason": reason, "at": now()}
    write_json(control_path(root, recipe_id), value)
    return value


class Coordinator:
    """Workers only enqueue operations; SQLite and Factory stay on this thread."""
    def __init__(self, store, counter):
        self.store, self.counter = store, counter
        self.owner = threading.get_ident()
        self.pending = queue.Queue()
        self.locks = {}
        self.lock_guard = threading.Lock()
        self.counter_interrupted = False

    def call(self, method, *args):
        if threading.get_ident() == self.owner:
            if method == "count_messages":
                if self.counter_interrupted:
                    raise ExecutionStopped("user_pause")
                return self.counter(*args)
            return getattr(self.store, method)(*args)
        future = Future()
        self.pending.put((future, method, args))
        return future.result()

    def pump(self, timeout=.05):
        try:
            future, method, args = self.pending.get(timeout=timeout)
        except queue.Empty:
            return
        try:
            future.set_result(self.call(method, *args))
        except KeyboardInterrupt:
            # The encoder may still return the interrupted request's response.
            # Do not let another dialogue consume it. A resumed run gets a new
            # coordinator/encoder; persistence RPCs continue while workers drain.
            self.counter_interrupted |= method == "count_messages"
            future.set_exception(ExecutionStopped("user_pause"))
            raise  # The owner loop records the durable pause.
        except BaseException as exc:
            future.set_exception(exc)

    def lock(self, key):
        with self.lock_guard:
            return self.locks.setdefault(key, threading.RLock())


class WorkerStore:
    def __init__(self, coordinator):
        self.coordinator, self.root = coordinator, coordinator.store.root

    def get(self, kind, key):
        return self.coordinator.call("get", kind, key)

    def objects(self, kind):
        return self.coordinator.call("objects", kind)

    def put(self, kind, key, value):
        return self.coordinator.call("put", kind, key, value)

    def append_event(self, kind, value):
        return self.coordinator.call("append_event", kind, value)

    def stage(self, name, inputs, operation):
        fingerprint = digest(payload(inputs))
        key = digest([name, fingerprint])
        # Also coalesce shared translations and identical reviewer requests.
        with self.coordinator.lock(key):
            row = self.coordinator.call("stage_read", key)
            if row and row["status"] == "complete":
                return row["payload"]
            self.coordinator.call("stage_start", key, name, fingerprint)
            try:
                result = payload(operation())
            except BaseException as exc:
                state = "interrupted" if isinstance(exc, (KeyboardInterrupt, ExecutionStopped)) else "failed"
                self.coordinator.call("stage_finish", key, state,
                                      {"error": type(exc).__name__ + ": " + str(exc)})
                raise
            self.coordinator.call("stage_finish", key, "complete", result)
            return result


class RequestGate:
    def __init__(self, root, recipe_id, maximum=2, failure_limit=5, resume=False):
        if not 1 <= maximum <= 16:
            raise ValueError("max-inflight must be between 1 and 16")
        self.root, self.recipe_id = Path(root), recipe_id
        self.maximum, self.current_limit = maximum, maximum
        self.failure_limit = failure_limit
        self.active = self.peak = self.failures = 0
        self.cooldown_until = 0.0
        self.stopped = False
        self.reason = None
        self.circuit_open = False
        self.condition = threading.Condition()
        self.waiters = []
        self.id = "execution-" + uuid4().hex
        self.started_at, self.started = now(), time.monotonic()
        self.capacity_events = 0
        path = control_path(root, recipe_id)
        if path.exists():
            control = json.loads(path.read_text(encoding="utf-8"))
            if control.get("paused") and not resume:
                raise ValueError("Pilot is paused; pass --resume after an explicit resume request")
            if resume:
                write_json(path, {"recipe_id": recipe_id, "paused": False,
                                  "resumed_at": now(), "previous_control": control})

    def check(self):
        if self.stopped:
            raise ExecutionStopped(self.reason or "execution stopped")
        path = control_path(self.root, self.recipe_id)
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("paused"):
            self.stop("user_pause")
        if self.stopped:
            raise ExecutionStopped(self.reason or "execution stopped")

    def stop(self, reason):
        with self.condition:
            if not self.stopped:
                self.stopped, self.reason = True, reason
            self.condition.notify_all()

    def capacity(self, seconds=15):
        with self.condition:
            self.current_limit = 1
            self.capacity_events += 1
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + min(30, max(0, seconds)))
            self.condition.notify_all()

    def technical_failure(self, exc):
        with self.condition:
            if getattr(exc, "_loom_failure_counted", False):
                return
            exc._loom_failure_counted = True
            self.failures += 1
            if ("at capacity" in str(exc).lower() or "429" in str(exc)) and time.monotonic() >= self.cooldown_until:
                self.capacity()
            if self.failures >= self.failure_limit:
                self.circuit_open = True
                self.stop("technical_circuit_open")

    @contextmanager
    def request(self):
        ticket, start = object(), time.monotonic()
        with self.condition:
            self.waiters.append(ticket)
            try:
                while True:
                    self.check()
                    if (self.waiters[0] is ticket and self.active < self.current_limit
                            and time.monotonic() >= self.cooldown_until):
                        self.waiters.pop(0)
                        self.active += 1
                        self.peak = max(self.peak, self.active)
                        break
                    self.condition.wait(.1)
            except BaseException:
                self.waiters.remove(ticket)
                self.condition.notify_all()
                raise
        try:
            yield time.monotonic() - start
        except ExecutionStopped:
            raise
        except Exception as exc:
            self.technical_failure(exc)
            raise
        else:
            with self.condition:
                self.failures = 0
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    def snapshot(self):
        return {"id": self.id, "recipe_id": self.recipe_id, "started_at": self.started_at,
                "elapsed_seconds": time.monotonic() - self.started, "max_inflight": self.maximum,
                "effective_inflight": self.current_limit, "peak_inflight": self.peak,
                "capacity_events": self.capacity_events, "technical_circuit_open": self.circuit_open,
                "paused": self.reason == "user_pause", "stop_reason": self.reason}


def run_workers(store, teacher, recipe, plans, counter, operation, *, concurrency=2,
                max_inflight=None, resume=False, on_completed=None):
    if not 1 <= concurrency <= 16:
        raise ValueError("concurrency must be between 1 and 16")
    gate = RequestGate(store.root, recipe.id, concurrency if max_inflight is None else max_inflight,
                       recipe.pilot.consecutive_failure_limit, resume)
    coordinator = Coordinator(store, counter)
    proxy = WorkerStore(coordinator)
    selected_ids = [p.id for p in plans]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Duplicate logical dialogue reservation")
    start_receipt = {**gate.snapshot(), "concurrency": concurrency, "selected_plan_ids": selected_ids,
                     "run_fingerprint": plans[0].run_fingerprint if plans else None}
    store.put("execution_start", gate.id, start_receipt)
    status_path = store.root / "execution" / (digest(recipe.id) + "-status.json")
    backend = getattr(teacher, "backend", None)
    prior_capacity = getattr(backend, "capacity_handler", None) if backend else None
    if backend:
        backend.capacity_handler = gate.capacity

    def worker(plan):
        gate.check()
        local_teacher = copy(teacher)
        local_teacher.store, local_teacher.runtime = proxy, gate
        return operation(proxy, local_teacher, plan,
                         lambda messages: coordinator.call("count_messages", messages))

    iterator, pending, completed = iter(plans), {}, []
    fatal = None
    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="loom-dialogue")

    def submit():
        while not gate.stopped and len(pending) < concurrency:
            try:
                plan = next(iterator)
            except StopIteration:
                return
            pending[pool.submit(worker, plan)] = plan.id

    try:
        submit()
        last_snapshot = 0.0
        while pending:
            try:
                coordinator.pump()
                try:
                    gate.check()
                except ExecutionStopped:
                    pass
                for future in [f for f in pending if f.done()]:
                    plan_id = pending.pop(future)
                    try:
                        value = future.result()
                        completed.append({"plan_id": plan_id, **value})
                        if value.get("technical_circuit_open"):
                            gate.circuit_open = True
                            gate.stop("technical_circuit_open")
                        if on_completed:
                            on_completed()
                    except ExecutionStopped:
                        pass
                    except BaseException as exc:
                        fatal = fatal or exc
                        gate.stop("worker_error")
                submit()
                if time.monotonic() - last_snapshot >= 2:
                    write_json(status_path, {**gate.snapshot(), "concurrency": concurrency,
                                            "active_plan_ids": list(pending.values()),
                                            "processed_slots": len(completed), "complete": False})
                    last_snapshot = time.monotonic()
            except KeyboardInterrupt:
                request_pause(store.root, recipe.id, "keyboard interrupt; save in-flight responses")
                gate.stop("user_pause")
                # Pump owner operations until already-started requests are durable.
            except BaseException as exc:
                fatal = fatal or exc
                gate.stop("coordinator_error")
                # Keep servicing queued persistence calls until workers drain.
    finally:
        pool.shutdown(wait=True)
        if backend:
            backend.capacity_handler = prior_capacity
    receipt = {**gate.snapshot(), "concurrency": concurrency, "selected_plan_ids": selected_ids,
               "processed_slots": len(completed), "completed": completed,
               "selection_complete": len(completed) == len(plans) and not gate.stopped,
               "dataset_complete": False, "finished_at": now(), "active_plan_ids": []}
    store.put("execution_result", gate.id, receipt)
    write_json(status_path, receipt)
    if fatal:
        raise fatal
    return receipt
