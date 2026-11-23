"""Inspect the role skill's actual artifacts, or start its pending durable stage."""

import argparse
import json
from pathlib import Path

from persona_loom.contracts import default_home
from persona_loom.service import Workbench

STAGES = {
    "evidence": {"identify", "research"},
    "dialogue": {"pilot", "dataset"},
    "review": {"pilot", "dataset", "evaluate"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=STAGES)
    parser.add_argument("run_id")
    parser.add_argument("--home", type=Path, default=default_home())
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    work = Workbench(args.home)
    run = work.store.get(args.run_id)
    allowed = STAGES[args.skill]
    if args.start:
        if run["stage_name"] not in allowed:
            parser.error("This skill does not execute the current stage.")
        run = work.start(args.run_id)
    results = {}
    for stage in allowed.intersection(run["results"]):
        entry = run["results"][stage]
        source = work.store.artifact_directory(run, stage)
        results[stage] = {
            "fingerprint": entry["fingerprint"],
            "summary": entry["result"]["summary"],
            "files": {k: str(source / v) for k, v in entry["result"]["artifacts"].items()},
        }
    print(
        json.dumps(
            {
                "run": args.run_id,
                "stage": run["stage_name"],
                "status": run["status"],
                "error": run["error"],
                "artifacts": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
