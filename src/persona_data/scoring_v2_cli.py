"""Offline-first v2 scoring: python -m persona_data.scoring_v2_cli --root ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scoring_v2_workspace import Workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "status", "preview", "report"):
        sub.add_parser(name)
    batch = sub.add_parser("batch")
    batch.add_argument("--start", type=int, default=1)
    label = sub.add_parser("label")
    label.add_argument("--start", type=int, required=True)
    label.add_argument("--choices", required=True)
    consent = sub.add_parser("consent")
    consent.add_argument("--instruction", required=True, help="Verbatim actual human authorization for this concrete preview")
    grade = sub.add_parser("grade")
    grade.add_argument("--phase", choices=["validation", "final"], required=True)
    args = parser.parse_args()
    workspace = Workspace(args.root)
    if args.command == "prepare":
        result = workspace.initialize()
    elif args.command == "status":
        result = workspace.status()
    elif args.command == "batch":
        result = workspace.batch(args.start)
    elif args.command == "label":
        result = workspace.record_labels(args.start, args.choices)
    elif args.command == "preview":
        result = workspace.preview_external()
    elif args.command == "consent":
        from .scoring_v2_runner import authorize
        result = authorize(workspace, args.instruction)
    elif args.command == "grade":
        from .scoring_v2_runner import grade_phase
        result = grade_phase(workspace, args.phase)
    else:
        from .scoring_v2_report import render_report
        result = render_report(workspace)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
