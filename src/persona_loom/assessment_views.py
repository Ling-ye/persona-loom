"""Comparable assessment summaries; each plotted observation identifies the original report."""

import itertools
import json
from collections import defaultdict
from pathlib import Path

from persona_data.loom.store import file_hash, read_rows
from persona_data.models import digest

from .catalog import load_json
from .eval_suites import read_context
from .version_tree import short_ids


def measures(result):
    sem = result["semantic"]
    failures = {
        d["case_id"]
        for d in result["deterministic"].get("details", [])
        if any(d.get(k) for k in ("empty", "truncated", "repeated"))
    }
    cases = []
    for d in sem["details"]:
        passed = d.get("overall", all(d[k] for k in sem["passed"])) and d["case_id"] not in failures
        cases.append({**d, "overall": passed})
    return cases, {"overall": sum(c["overall"] for c in cases), **sem["passed"]}


class Assessments:
    def __init__(self, catalog, suites):
        self.catalog = catalog
        self.store = catalog.store
        self.suites = suites

    def records(self, role):
        self.catalog.role(role)
        with self.store.db() as db:
            saved = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM assessments WHERE role=? ORDER BY created DESC,id", (role,)
                )
            ]
            partials = db.execute(
                "SELECT id,spec,created,status FROM runs WHERE json_extract(spec,'$.role_id')=? AND "
                "json_extract(spec,'$.kind')='evaluation' AND id NOT IN (SELECT id FROM assessments)",
                (role,),
            ).fetchall()
        for row in partials:
            spec = json.loads(row["spec"])
            split = spec["suite_split"]
            root = self.store.directory(row["id"])
            result = root / ("cross-inference" if split in {"A", "B"} else "result-" + split)
            status = {
                "cancelled": "用户取消",
                "interrupted": "已中断",
                "failed": "失败",
                "pending": "待开始",
            }.get(row["status"])
            if not status:
                cross = result / "run.json"
                inferred = (result / "manifest.json").is_file() or (
                    cross.is_file() and load_json(cross).get("status") == "completed"
                )
                status = "待评审" if inferred else "推理中"
            saved.append(
                {
                    "id": row["id"],
                    "version": spec["evaluation_version"],
                    "suite_id": spec["suite_id"],
                    "split": split,
                    "created": row["created"],
                    "status": status,
                    "partial": True,
                    "responses": {split: str(result / "responses.jsonl")},
                }
            )
        return sorted(saved, key=lambda r: r["created"], reverse=True)

    def summaries(self, role):
        entries = []
        for r in self.records(role):
            base = {
                k: r.get(k)
                for k in (
                    "id",
                    "version",
                    "created",
                    "completed_at",
                    "status",
                    "suite_id",
                    "split",
                    "quality_passed",
                )
            }
            if not r.get("suite_id"):
                report = self.detail(role, r["id"], transcripts=False)
                mapped = [
                    {**base, "suite_id": p["suite_id"], "split": s}
                    for s, p in report["parts"].items()
                    if p.get("suite_id")
                ]
                if mapped:
                    entries.extend(mapped)
                    continue
            entries.append(base)
        return entries

    def detail(self, role, ident, *, transcripts=True):
        with self.store.db() as db:
            found = db.execute(
                "SELECT payload FROM assessments WHERE role=? AND id=?", (role, ident)
            ).fetchone()
        if not found:
            partial = next((v for v in self.records(role) if v["id"] == ident and v.get("partial")), None)
            if not partial:
                raise ValueError("当前角色没有这份评测报告。")
            raw = Path(partial["responses"][partial["split"]])
            answers = []
            if transcripts and raw.is_file():
                for line in raw.read_text(encoding="utf-8").splitlines():
                    try:
                        answers.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            elif transcripts and (raw.parent / "progress.json").is_file():
                answers = load_json(raw.parent / "progress.json").get("rows", [])
            return {
                **partial,
                "suite_name": self.suites.get(role, partial["suite_id"])["name"],
                "parts": {},
                "partial_answers": answers,
            }
        entry = json.loads(found[0])
        path = Path(entry["report"])
        view = {
            k: entry.get(k)
            for k in (
                "id",
                "version",
                "created",
                "completed_at",
                "status",
                "quality_passed",
                "user_accepted",
                "suite_id",
                "split",
            )
        }
        view["parts"] = {}
        if not path.is_file() or file_hash(path) != entry.get("report_sha256"):
            return {**view, "status": "历史报告缺失或指纹已改变"}
        report = load_json(path)
        if not report.get("results") or not report.get("semantic_rubric"):
            return {
                **view,
                "history": {
                    k: report[k]
                    for k in (
                        "status",
                        "training_complete",
                        "runner_stopped",
                        "saved_replies",
                        "complete_conversations",
                        "full_acceptance",
                    )
                    if k in report
                },
            }
        root = path.parent
        model = self.catalog.version(role, entry["version"])
        view.update(
            suite_name=report.get("suite_name"),
            exposure=report.get("exposure")
            or ("回归测评" if entry.get("regression") else "历史测评 · 训练题目曝光范围未核实"),
            rubric=report["semantic_rubric"],
        )
        for split, result in report["results"].items():
            if not isinstance(result, dict) or "semantic" not in result:
                continue
            cases, counts = measures(result)
            raw = Path(entry.get("responses", {}).get(split, ""))
            expected = entry.get("response_hashes", {}).get(split)
            if not expected and (raw.parent / "manifest.json").is_file():
                expected = load_json(raw.parent / "manifest.json").get("files", {}).get(raw.name)
            if expected and (not raw.is_file() or file_hash(raw) != expected):
                view["status"] = "回答文件缺失或指纹已改变"
                continue
            suite_id = report.get("suite_id")
            basis = report.get("basis")
            if not suite_id:
                case_file = root / "evaluation" / (split + ".jsonl")
                if case_file.is_file():
                    sha = file_hash(case_file)
                    research = root / "research.json"
                    for item in self.suites.list(role):
                        suite = self.suites.get(role, item["id"])
                        reference = suite.get("context", {}).get("research", {})
                        if (
                            suite["parts"].get(split, {}).get("hash") == sha
                            and reference
                            and research.is_file()
                            and reference["hash"] == file_hash(research)
                        ):
                            suite_id = suite["id"]
                            view["suite_name"] = suite["name"]
                            break
                request = root / f"result-{split}/request.json"
                if suite_id and request.is_file() and result["semantic"].get("judge"):
                    req = load_json(request)
                    basis = {
                        "suite": suite_id,
                        "split": split,
                        "template": model["base"]["template"],
                        "system": req["system"],
                        "decoding": req["decoding"],
                        "seed": req["decoding_seed"],
                        "quantization": req.get("inference_quantization_bit"),
                        "judge": result["semantic"]["judge"],
                        "rubric": report["semantic_rubric"],
                    }
            suite = self.suites.get(role, suite_id) if suite_id else None
            if transcripts:
                by_id = defaultdict(list)
                if raw.is_file():
                    for r in read_rows(raw):
                        by_id[r["case_id"]].append(
                            {
                                k: r[k]
                                for k in (
                                    "turn",
                                    "messages",
                                    "text",
                                    "history",
                                    "response",
                                    "user",
                                    "finish_reason",
                                )
                                if k in r
                            }
                        )
                citations = {}
                if suite and any(c.get("judge_evidence_ids") for c in cases):
                    if suite["kind"] == "cross-topic":
                        self.suites.cases(suite, split)
                        evidence = load_json(Path(suite["folder"]) / "evidence.json")
                    else:
                        evidence = read_context(suite.get("context", {}), self.catalog.role(role))["evidence"]
                    citations = {
                        e["id"]: {
                            k: e[k]
                            for k in ("id", "quote", "url", "speaker", "start", "offset", "end")
                            if k in e
                        }
                        for e in evidence
                    }
                for c in cases:
                    c["turns"] = by_id[c["case_id"]]
                    c["citations"] = [citations[k] for k in c.get("judge_evidence_ids", []) if k in citations]
            total = result["semantic"]["cases"]
            expected_total = suite["counts"].get(split) if suite else None
            view["parts"][split] = {
                "counts": counts,
                "total": total,
                "cases": cases if transcripts else [],
                "suite_id": suite_id,
                "complete": bool(
                    total
                    and total == len(cases) == len({c["case_id"] for c in cases})
                    and total == expected_total
                    and report.get("execution_completed")
                ),
                "group": digest([role, model["base"]["sha256"], basis]) if basis else None,
                "basis": basis,
            }
        return view

    def series(self, role, suite_id, split, version, mode, metric):
        self.suites.check_split(role, suite_id, split)
        selected = self.catalog.version(role, version)
        versions = {v["id"]: v for v in self.catalog.versions(role, selected["base"]["sha256"])}
        labels = short_ids(versions.values())
        groups = defaultdict(list)
        for entry in self.records(role):
            vid = entry["version"]
            if entry.get("partial") or vid not in versions or (mode == "time" and vid != version):
                continue
            if entry.get("suite_id") and entry["suite_id"] != suite_id:
                continue
            report = self.detail(role, entry["id"], transcripts=False)
            part = report["parts"].get(split, {})
            if part.get("suite_id") != suite_id or not part.get("complete") or not part.get("group"):
                continue
            if metric not in part["counts"]:
                continue
            completed = report["completed_at"]
            if not completed:
                with self.store.db() as db:
                    event = db.execute(
                        "SELECT at FROM events WHERE run_id=? AND kind='stage_finished' AND json_extract(payload,'$.stage')='evaluate' ORDER BY seq DESC LIMIT 1",
                        (entry["id"],),
                    ).fetchone()
                completed = event[0] if event else None
            if not completed:
                continue
            passed = part["counts"][metric]
            groups[part["group"]].append(
                {
                    "report": entry["id"],
                    "version": vid,
                    "label": labels[vid],
                    "parent": versions[vid].get("parent"),
                    "at": completed,
                    "passed": passed,
                    "total": part["total"],
                    "rate": passed / part["total"],
                    "basis": part["basis"],
                }
            )
        result = []
        for key, points in groups.items():
            points.sort(key=lambda p: (p["at"], p["report"]))
            if mode == "versions":
                last = {p["version"]: p for p in points}
                points = sorted(
                    last.values(), key=lambda p: (versions[p["version"]]["created"], p["version"])
                )
                edges = [[last[p["parent"]]["report"], p["report"]] for p in points if p["parent"] in last]
            else:
                edges = [[a["report"], b["report"]] for a, b in itertools.pairwise(points)]
            basis = points[0]["basis"]
            for p in points:
                p.pop("basis")
            result.append({"group": key, "basis": basis, "points": points, "edges": edges})
        return result
