"""Measure exact, lossless packing of historical actor prompts without model calls."""
import argparse
import json
from pathlib import Path

from persona_data.loom.performance import distribution
from persona_data.loom.prompt_packing import MARKER, pack, render_prompt, unpack
from persona_data.loom.store import Store, write_json
from persona_data.models import digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("recipe_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Packing audit output already exists")
    rows = []
    with Store(args.workspace, read_only=True) as store:
        run = store.get("run_binding", args.recipe_id)
        for row in store.connection.execute("SELECT id,payload FROM objects WHERE kind='teacher_call' ORDER BY id"):
            call = json.loads(row["payload"])
            if call.get("purpose") != "character_turn" or run["id"] not in call["prompt"]:
                continue
            instruction, text = call["prompt"].split(MARKER, 1)
            data = json.loads(text)
            packed = pack(data)
            if unpack(packed) != data or render_prompt(instruction, data) != call["prompt"]:
                raise ValueError("Historical task data changed during packing")
            compressed = render_prompt(instruction, data, "compact_v1")
            rows.append({"call_id": row["id"], "task_data_sha256": digest(data),
                         "legacy_characters": len(call["prompt"]), "compact_characters": len(compressed),
                         "lossless_roundtrip": True})
    before, after = sum(r["legacy_characters"] for r in rows), sum(r["compact_characters"] for r in rows)
    report = {"recipe_id": args.recipe_id, "run_fingerprint": run["id"], "teacher_calls_made": 0,
              "actor_prompts_checked": len(rows), "all_lossless": True,
              "legacy_characters": distribution([r["legacy_characters"] for r in rows]),
              "compact_characters": distribution([r["compact_characters"] for r in rows]),
              "character_reduction_fraction": 1 - after / before if before else None,
              "inference_speedup_measured": False, "rows": rows}
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
