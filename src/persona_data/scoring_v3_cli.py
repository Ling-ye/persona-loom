"""python -m persona_data.scoring_v3_cli --root <llm-training> <command>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scoring_v3_workspace import Workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "freeze", "status", "preview", "report"):
        sub.add_parser(name)
    batch = sub.add_parser("batch")
    batch.add_argument("--start", type=int, default=1)
    batch.add_argument("--count", type=int, default=3)
    for name in ("label", "amend"):
        label = sub.add_parser(name)
        label.add_argument("--number", type=int, required=True)
        label.add_argument("--choice", choices=["A", "B", "tie", "both_bad", "相当", "都不喜欢"], required=True)
        label.add_argument("--verbatim", required=True, help="Actual user reply; never generate human labels")
    consent = sub.add_parser("consent")
    consent.add_argument("--instruction", required=True, help="Actual new-round approval for the exact preview")
    grade = sub.add_parser("grade")
    grade.add_argument("--phase", choices=["validation", "final"], required=True)
    args = parser.parse_args()
    w = Workspace(args.root)
    if args.command == "prepare":
        result = w.initialize()
    elif args.command == "freeze":
        result = w.freeze()
    elif args.command == "status":
        result = w.status()
    elif args.command == "batch":
        result = w.batch(args.start, args.count)
    elif args.command in ("label", "amend"):
        result = (w.label if args.command == "label" else w.amend_label)(args.number, args.choice, args.verbatim)
    elif args.command == "preview":
        result = w.preview_external()
    elif args.command == "consent":
        from .scoring_v3_runner import authorize

        result = authorize(w, args.instruction)
    elif args.command == "grade":
        from .scoring_v3_runner import grade_phase

        result = grade_phase(w, args.phase)
    else:
        from .scoring_v3_report import render_report

        result = render_report(w)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
