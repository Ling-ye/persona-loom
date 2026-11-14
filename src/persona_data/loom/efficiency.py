"""Versioned production efficiency policy (never enabled for historical recipes)."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from copy import deepcopy

from ..models import digest, now
from .execution import ExecutionStopped, control_path
from .store import write_json


def enabled(teacher):
    return getattr(teacher, "efficiency", None) is not None


def relevance(query, text):
    def grams(value):
        return {value[i:i + 2] for i in range(len(value) - 1)}
    a, b = grams(query), grams(text)
    return len(a & b) / max(1, len(a))


def evidence_view(item):
    # Keep exact quotes and their entire bounded source context. Only indexing,
    # import lineage and redundant raw-document fields are omitted from prompts.
    keys = ("id", "source_sha256", "source_ids", "quote", "meaning", "speaker", "attribution",
            "context_before", "context_after", "preceding_question", "uses", "canon",
            "limitations", "split", "fact_topic", "time_locator")
    return {k: item[k] for k in keys if k in item}


def focus_references(references, guidance, query, maximum=4):
    """Rank by causal input and facet meaning, retaining stable reference IDs."""
    descriptions = {key: " ".join(str(f.get(k, "")) for k in ("when", "guidance", "limitations"))
                    for f in guidance for key in f.get("reference_ids", [])}
    ranked = sorted(references, key=lambda k: (
        -relevance(query, descriptions.get(k, "") + references[k]["quote"]
                   + references[k].get("context_before", "")), k))
    # Diversify source facets; keyword matches alone must not select four variants
    # of the same speaking move.
    # With an expanded budget that can cover every available facet, reserve
    # those slots for facets first. An unrelated primary source must not consume
    # the first slot and silently leave a direction without evidence. Preserve
    # the historical four-reference ordering for existing recipes.
    available_facets = {f["id"] for f in guidance
                        if set(f.get("reference_ids", [])) & references.keys()}
    cover_all = maximum > 4 and len(available_facets) <= maximum
    selected, represented = [], set()
    for key in ranked:
        facets = {f["id"] for f in guidance if key in f.get("reference_ids", [])}
        if not facets - represented and (selected or cover_all):
            continue
        selected.append(key)
        represented.update(facets)
        if len(selected) == maximum:
            break
    selected += [k for k in ranked if k not in selected][:maximum - len(selected)]
    return {k: evidence_view(references[k]) for k in selected}, [
        {**f, "reference_ids": [k for k in f.get("reference_ids", []) if k in selected]} for f in guidance]


def project_data(data, maximum=4):
    result = deepcopy(data)
    query = json.dumps(result.get("messages", result.get("slots", result.get("candidate", result))),
                       ensure_ascii=False)
    if "style_references" in result:
        result["style_references"], result["voice_guidance"] = focus_references(
            result["style_references"], result.get("voice_guidance", []), query, maximum)
    if isinstance(result.get("voice_profile"), list):
        profile = result.pop("voice_profile")
        refs = {e["id"]: e for f in profile for e in f["anchors"]}
        guide = [{**{k: v for k, v in f.items() if k != "anchors"},
                  "reference_ids": [e["id"] for e in f["anchors"]]} for f in profile]
        refs, guide = focus_references(refs, guide, query, maximum)
        result["voice_profile"] = {"directions": guide, "anchors": refs}
    def compact(value):
        if isinstance(value, list):
            return [compact(v) for v in value]
        if isinstance(value, dict):
            if "quote" in value and "source_sha256" in value:
                return evidence_view(value)
            return {k: compact(v) for k, v in value.items()}
        return value
    return compact(result)


def configure(teacher, recipe, *, phase="pilot"):
    policy = recipe.optimization.efficiency if recipe.optimization else None
    if policy is None:
        return
    teacher.efficiency = policy
    teacher.optimization = recipe.optimization
    teacher.efficiency_recipe = recipe
    if not getattr(teacher, "budget", None):
        teacher.budget = UsageBudget(teacher.store, recipe, phase)
    teacher.budget.set_phase(phase)


class UsageBudget:
    """Reserve before admission, persist actual usage, drain already admitted calls.

    One instance is shared by shallow-copied worker teachers. An unknown interrupted
    request retains its reservation until an operator can reconcile it; resuming
    must never turn unreported usage into zero cost.
    """
    def __init__(self, store, recipe, phase):
        self.root, self.recipe, self.phase = store.root, recipe, phase
        self.policy = recipe.optimization.efficiency
        self.path = self.root / "efficiency-usage.json"
        self.lock, self.semaphore = threading.RLock(), threading.BoundedSemaphore(3)
        self.state = (json.loads(self.path.read_text()) if self.path.exists() else {
            "kind": "character_efficiency_usage_v1", "recipe_sha256": digest(recipe.model_dump(mode="json")),
            "started_at": now(), "requests": {}, "active_seconds": 0.0})
        if self.state["recipe_sha256"] != digest(recipe.model_dump(mode="json")):
            raise ValueError("Usage ledger belongs to another recipe")
        self.started = time.monotonic()
        self.last_phase = phase

    def set_phase(self, phase):
        with self.lock:
            self.save()
            self.phase = self.last_phase = phase

    def check(self):
        path = control_path(self.root, self.recipe.id)
        if path.exists() and json.loads(path.read_text()).get("paused"):
            raise ExecutionStopped("user_pause")

    def save(self):
        self.state["updated_at"] = now()
        elapsed = time.monotonic() - self.started
        self.state["active_seconds"] += elapsed
        phases = self.state.setdefault("phase_seconds", {})
        phases[self.last_phase] = phases.get(self.last_phase, 0) + elapsed
        self.started = time.monotonic()
        write_json(self.path, self.state)

    def totals(self, phase=None):
        rows = [r for r in self.state["requests"].values() if phase is None or r["phase"] == phase]
        return {"calls": len(rows), "input_tokens": sum(r.get("input_tokens", r["reserved_input_tokens"]) for r in rows),
                "cached_input_tokens": sum(r.get("cached_input_tokens", 0) for r in rows),
                "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
                "elapsed_seconds_sum": sum(r.get("elapsed_seconds", 0) for r in rows),
                "unsettled_calls": sum(r["state"] not in {"completed", "failed_accounted"} for r in rows)}

    @contextmanager
    def request(self, call_id, purpose, prompt):
        if self.policy.version == "character-efficiency/2":
            from .request_accounting import reserve
            with reserve(self, call_id, purpose, prompt) as row:
                yield row
            return
        self.check()
        with self.semaphore:
            with self.lock:
                self.check()
                if call_id in self.state["requests"]:
                    raise ExecutionStopped("unreconciled_request:" + call_id)
                reserve = 14000 + len(prompt.encode("utf-8"))  # conservative upper reservation, not measured usage
                limit_calls, limit_input = ((self.policy.pilot_calls, self.policy.pilot_input_tokens)
                                            if self.phase == "pilot" else
                                            (self.policy.total_calls, self.policy.total_input_tokens))
                if self.phase == "regression":
                    limit_calls, limit_input = 8, 250000
                totals = self.totals(self.phase if self.phase in {"pilot", "regression"} else None)
                if totals["calls"] + 1 > limit_calls or totals["input_tokens"] + reserve > limit_input:
                    self.state["stopped_reason"] = "budget_admission_limit"
                    self.save()
                    raise ExecutionStopped("budget_admission_limit")
                row = {"phase": self.phase, "purpose": purpose, "state": "reserved", "at": now(),
                       "reserved_input_tokens": reserve}
                self.state["requests"][call_id] = row
                self.save()
            yield row

    def settle(self, call_id, receipt):
        if self.policy.version == "character-efficiency/2":
            from .request_accounting import close
            return close(self, call_id, receipt)
        with self.lock:
            row = self.state["requests"][call_id]
            backend = receipt.get("backend_receipt") or {}
            usage = backend.get("usage")
            if usage is not None:
                for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
                    row[key] = sum(u.get(key, 0) for u in usage)
                row["state"] = "completed"
            elif backend.get("cache_hit"):
                row.update(input_tokens=0, cached_input_tokens=0, output_tokens=0, state="completed")
            else:
                row["state"] = "usage_unknown"
            row["elapsed_seconds"] = receipt["elapsed_seconds"]
            self.save()


def pilot_efficiency_report(store, teacher, records):
    """Same-size, reply-normalized measured baseline; no currency estimate."""
    record_hash = digest(sorted(digest(r) for r in records))
    try:
        previous = store.get("efficiency_gate", teacher.efficiency_recipe.id)
    except ValueError:
        previous = None
    if previous:
        if previous["records_sha256"] != record_hash:
            raise ValueError("Pilot efficiency gate cannot be reused for changed samples")
        return previous
    from .character_data_review import first_pass_report
    teacher.budget.save()
    totals = teacher.budget.totals("pilot")
    rows = [r for r in teacher.budget.state["requests"].values() if r["phase"] == "pilot"]
    recurring = sum(not r["purpose"].startswith("pilot_plan") for r in rows)
    turns = sum(r["plan"]["turns"] for r in records)
    # v12: 12 dialogues, 58 accepted replies, 210 dialogue calls including repairs,
    # 227 total calls, 5,826,981 total input, 4,680.35s pilot wall clock.
    ratio = turns / 58
    wall = teacher.budget.state.get("phase_seconds", {}).get("pilot", teacher.budget.state["active_seconds"])
    call_reduction = 1 - recurring / (210 * ratio)
    input_reduction = 1 - totals["input_tokens"] / (5826981 * ratio)
    throughput = 4680.35 * ratio / max(wall, .001)
    quality = first_pass_report(store, teacher.efficiency_recipe, records)
    checks = {"all_12_qualified": len(records) == 12, "first_pass_at_least_10": quality["first_pass"] >= 10,
              "recurring_calls_reduced_30_percent": call_reduction >= .30,
              "input_reduced_50_percent": input_reduction >= .50,
              "reply_normalized_throughput_doubled": throughput >= 2,
              "pilot_budget": totals["calls"] <= teacher.efficiency.pilot_calls
                  and totals["input_tokens"] <= teacher.efficiency.pilot_input_tokens,
              "all_usage_known": totals["unsettled_calls"] == 0}
    if teacher.efficiency.version == "character-efficiency/2":
        checks["voice_supported_at_least_8"] = quality["voice_results"].get("supported", 0) >= 8
    return {"kind": "character_efficiency_gate_v1", "records_sha256": record_hash,
            "passed": all(checks.values()), "checks": checks, "usage": totals,
            "assistant_replies": turns, "recurring_calls": recurring, "active_wall_seconds": wall,
            "recurring_call_reduction": call_reduction, "input_reduction": input_reduction,
            "reply_normalized_throughput_ratio": throughput,
            "raw_dialogue_throughput_ratio": 4680.35 / max(wall, .001), "quality": quality,
            "baseline_manifest_sha256": "e78f46d4a5ee0ed4dd6829c293ac208d1ade941e4b11d5b83670c6c6207adc52",
            "cost_currency": None, "same_model_independent_calls": True}
