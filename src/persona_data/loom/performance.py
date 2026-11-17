"""Performance receipts distinguish network work, cache hits and elapsed wall time."""
import json
import math
import statistics
from collections import Counter, defaultdict

from ..models import digest, now
from .pilot import progress


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "sum": 0, "p50": None, "p95": None}
    return {"count": len(values), "sum": round(sum(values), 3),
            "p50": round(statistics.median(values), 3),
            "p95": round(values[max(0, math.ceil(len(values) * .95) - 1)], 3)}


def report(store, recipe):
    starts = [r for r in store.objects("execution_start") if r["recipe_id"] == recipe.id]
    ids = {r["id"] for r in starts}
    executions = [r for r in store.objects("execution_result") if r["id"] in ids]
    events = [r for r in store.objects("request_completed") if r["execution_id"] in ids]
    failed = [r for r in store.objects("request_failure") if r["execution_id"] in ids]
    purpose = defaultdict(list)
    calls = {r["call_id"]: store.get("teacher_call", r["call_id"]) for r in events}
    for event in events:
        purpose[event["purpose"]].append(event)
    aggregates = {}
    for name, items in purpose.items():
        fresh = [e for e in items if (e.get("backend_receipt") or {}).get("cache_hit") is False]
        receipts = [calls[e["call_id"]] for e in fresh]
        usage = [u for e in fresh for u in e["backend_receipt"].get("usage", [])]
        input_tokens = sum(u.get("input_tokens", 0) for u in usage)
        cached_tokens = sum(u.get("cached_input_tokens", 0) for u in usage)
        before = sum(r.get("uncompressed_prompt_characters", 0) for r in receipts)
        after = sum(r.get("prompt_characters", 0) for r in receipts)
        aggregates[name] = {
            "completed_requests": len(items), "fresh_network_requests": len(fresh),
            "backend_cache_hits": sum((e.get("backend_receipt") or {}).get("cache_hit") is True for e in items),
            "unknown_cache_status": sum(e.get("backend_receipt") is None for e in items),
            "network_seconds": distribution([e["elapsed_seconds"] for e in fresh]),
            "queue_seconds": distribution([e["queue_seconds"] for e in items]),
            "prompt_characters": distribution([r["prompt_characters"] for r in receipts]),
            "uncompressed_characters": before,
            "prompt_character_reduction_fraction": (1 - after / before) if before else None,
            "input_tokens": input_tokens, "cached_input_tokens": cached_tokens,
            "cache_fraction": cached_tokens / input_tokens if input_tokens else None,
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage)}
    repairs = [r for r in store.objects("suffix_repair") if r["target_record_id"].startswith(recipe.id + ":")]
    accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")]
    current_path = store.root / "execution" / (digest(recipe.id) + "-status.json")
    current = json.loads(current_path.read_text(encoding="utf-8")) if current_path.exists() else None
    return {
        "recorded_at": now(), **progress(store, recipe, persist=False),
        "execution_count": len(starts), "finished_execution_count": len(executions),
        "finished_batch_wall_seconds": sum(r["elapsed_seconds"] for r in executions),
        "wall_time_scope": "finished invocations only; includes queueing, retries, local checks and persistence",
        "current_execution": current, "executions": executions,
        "failed_request_seconds": distribution([r["elapsed_seconds"] for r in failed]),
        "fresh_request_metrics": aggregates,
        "referenced_historical_calls_included": False,
        "repair_attempts": len(repairs), "preserved_assistant_turns": sum(r["preserved_assistant_turns"] for r in repairs),
        "repair_prefixes": [{k: r[k] for k in ("source_record_id", "target_record_id", "preserved_assistant_turns",
                                              "prefix_basis", "full_dialogue_review_required")} for r in repairs],
        "accepted_by_turns": dict(Counter(str(r["plan"]["turns"]) for r in accepted)),
        "accepted_by_category": dict(Counter(r["plan"]["category"] for r in accepted)),
        "same_source_automatic_review": True, "human_calibrated": False,
        "speedup_claim": None,
        "comparison_note": "Historical latency is a reference, not a controlled provider-load comparison."}
