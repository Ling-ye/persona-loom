"""Run a bounded, independent benchmark from a verified paused SQLite snapshot."""
import argparse
import json
import shutil
import sqlite3
from pathlib import Path

from persona_data.loom.audit import audit_pilot
from persona_data.loom.cli import recipe_at, teacher_at
from persona_data.loom.generation import generate
from persona_data.loom.optimization_versions import fork_scenarios
from persona_data.loom.performance import report
from persona_data.loom.pilot import quota_slots
from persona_data.loom.store import Store, file_hash, write_json, write_rows, writer_lock
from persona_data.loom.tokenization import FactoryCounter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-recipe", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--teacher-config", type=Path, required=True)
    parser.add_argument("--persona-id", required=True)
    parser.add_argument("--factory-python", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-count", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if file_hash(args.snapshot) != args.snapshot_sha256:
        raise ValueError("Paused source snapshot hash mismatch")
    with sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True) as source:
        if source.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Paused source snapshot is not intact")
    recipe, source_recipe = recipe_at(args.recipe), recipe_at(args.source_recipe)
    ids = [s["id"] for s in quota_slots(recipe)[:args.target_count]]
    if not 1 <= args.target_count <= sum(recipe.targets.values()):
        raise ValueError("Invalid bounded target count")
    if args.output.exists():
        raise ValueError("Choose a new immutable benchmark output directory")
    with writer_lock(args.workspace):
        database = args.workspace / "loom.sqlite"
        if not database.exists():
            shutil.copyfile(args.snapshot, database)
        with Store(args.workspace) as store:
            teacher = teacher_at(store, args.teacher_config)
            fork = fork_scenarios(store, source_recipe, recipe, teacher, args.persona_id)
            store.put("benchmark_source", recipe.id, {
                "recipe_id": recipe.id, "snapshot_sha256": args.snapshot_sha256,
                "source_recipe_id": source_recipe.id, "scope": "independent optimization benchmark"})
            accepted = {r["plan"]["id"] for r in store.objects("accepted")}
            done = {r["plan_id"] for r in store.objects("attempt_outcome") if r["status"] == "rejected"
                    and r["recipe_id"] == recipe.id}
            if set(ids) & done:
                # Normal resumption of a partial slot is handled by generate. Exhausted
                # benchmark slots cannot be replaced with easier later scenarios.
                exhausted = [i for i in ids if i not in accepted and sum(
                    o["plan_id"] == i and o["status"] == "rejected" for o in store.objects("attempt_outcome")
                ) >= recipe.max_attempts_per_slot]
                if exhausted:
                    raise ValueError("Benchmark slots exhausted; do not substitute later scenarios: " + str(exhausted))
            count = len(set(ids) - accepted)
            result = None
            try:
                if count:
                    with FactoryCounter(args.factory_python, args.model) as counter:
                        result = generate(store, teacher, recipe, args.persona_id, max_new=count,
                                          count_messages=counter, concurrency=args.concurrency,
                                          max_inflight=args.max_inflight, resume=args.resume)
                args.output.mkdir(parents=True)
                audit = audit_pilot(store, recipe, args.target_count, args.factory_python, args.model,
                                    args.output / "audit")
                write_json(args.output / "fork.json", fork)
                write_json(args.output / "result.json", result)
                write_json(args.output / "throughput.json", report(store, recipe))
                write_rows(args.output / "attempts.jsonl", [r for r in store.objects("attempt_outcome")
                                                           if r["recipe_id"] == recipe.id])
                write_rows(args.output / "suffix-repairs.jsonl", [r for r in store.objects("suffix_repair")
                    if r["target_record_id"].startswith(recipe.id + ":")])
                complete = audit["checkpoint_complete"] and audit["factory_labels_verified"]
                write_json(args.output / "benchmark.json", {
                    "recipe_id": recipe.id, "target_count": args.target_count, "passed": complete,
                    "snapshot_sha256": args.snapshot_sha256, "output": str(args.output),
                    "dataset_release": False, "human_calibrated": False, "expand_automatically": False})
                print(json.dumps({"benchmark_passed": complete, "output": str(args.output)}), flush=True)
                return 0 if complete else 2
            finally:
                write_json(args.workspace / "benchmark-throughput-latest.json", report(store, recipe))


if __name__ == "__main__":
    raise SystemExit(main())
