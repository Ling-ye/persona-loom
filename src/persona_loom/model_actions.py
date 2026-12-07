"""Operations on immutable model versions, independent of the originating training job."""

import uuid
from pathlib import Path

from lf_tools import artifacts
from lf_tools.config import Evaluation
from lf_tools.evaluation import freeze
from persona_data.loom.store import file_hash, read_rows

from .catalog import Catalog, load_json
from .datasets import EVAL_SPLITS, checked_paths, materialize_protocol
from .training import bundle_configs, resolve_factory, resolve_model


def assessment(catalog, row):
    root = catalog.store.directory(row["id"])
    path = root / "evaluation-report.json"
    report = load_json(path)
    version = row["spec"].get("evaluation_version") or catalog.store.artifact_directory(row, "train").name
    accepted = root / "user-acceptance.json"
    return {
        "id": row["id"],
        "version": version,
        "role": catalog.role_for_spec(row["spec"]),
        "created": row["created"],
        "completed_at": report.get("completed_at"),
        "suite_id": report.get("suite_id", ""),
        "split": report.get("split", ""),
        "response_hashes": {s: file_hash(p) for s in report.get("results", {})
                            if (p := root / ("cross-inference" if s in {"A", "B"} else f"result-{s}") /
                                "responses.jsonl").is_file()},
        "dataset": row["spec"].get("dataset_id", ""),
        "report": str(path),
        "report_sha256": file_hash(path),
        "status": "执行完成",
        "quality_passed": report["quality_passed"],
        "user_accepted": load_json(accepted)["accepted"] if accepted.exists() else None,
        "regression": not report["comparison"].get("independent_final_test", False),
        "protocols": {
            s: file_hash(root / f"protocol-{s}/cases.jsonl")
            for s in EVAL_SPLITS
            if (root / f"protocol-{s}/cases.jsonl").exists()
        },
        "responses": {s: str(root / ("cross-inference" if s in {"A", "B"} else f"result-{s}") / "responses.jsonl")
                      for s in report.get("results", EVAL_SPLITS)},
    }


def evaluation_inputs(root, spec, registry):
    catalog = Catalog(registry)
    version = catalog.version(spec.role_id, spec.evaluation_version, verify=True)
    dataset = catalog.dataset(spec.role_id, spec.dataset_id)
    from shutil import copyfile

    with checked_paths(dataset) as paths:
        materialize_protocol(root, dataset, paths)
        copyfile(paths["records"], root / "records.jsonl")
    base = resolve_model(root, spec)
    if base["sha256"] != version["base"]["sha256"]:
        raise ValueError("独立评测底座指纹发生改变。")
    factory, python = resolve_factory(spec)
    bundle = bundle_configs(
        root, spec, base, factory, python, {"bf16": True}, version.get("method") == "qlora"
    )
    from lf_tools import data

    checked = root / "dataset"
    if checked.exists():
        artifacts.verify(checked)
    else:
        data.build(bundle, checked)
    for split in EVAL_SPLITS:
        cases, protocol = root / "evaluation" / (split + ".jsonl"), root / f"protocol-{split}"
        if protocol.exists():
            artifacts.verify(protocol)
        else:
            bundle.evaluation = Evaluation(
                name=dataset["id"] + "-" + split,
                cases=cases,
                purpose=split,
                system_mode="empty",
                max_new_tokens=384,
                temperature=0,
                expected_cases=len(read_rows(cases)),
                seed=spec.seed,
            )
            freeze(bundle, protocol, dataset=checked)
    return root, version, bundle


def continuation_branch(catalog, selected):
    names = catalog.branches(selected["role"], selected["base"]["sha256"])
    matches = [name for name, head in names.items() if head == selected["id"]]
    if "main" in matches:
        return "main"
    if len(matches) == 1:
        return matches[0]
    return f"from-{selected['id'][:8]}-{uuid.uuid4().hex[:12]}"


def start_version_task(
    work, role, version, dataset, *, evaluate=False, branch=None, comparison="", **options
):
    selected = work.catalog.version(role, version, verify=True)
    profile = work.catalog.role(role)
    value = {
        "supplement_web": False,
        **options,
        "role_id": role,
        "character": profile["name"],
        "world": profile["world"],
        "dataset_id": dataset,
        "model": selected["base"]["path"],
        "template": selected["base"]["template"],
        "branch": branch or ("main" if evaluate else continuation_branch(work.catalog, selected)),
    }
    if evaluate:
        value.update(evaluation_version=version, comparison_version=comparison)
    else:
        value.update(parent_version=version)
    run = work.create(value)
    work.start(run)
    return run


def assessment_details(catalog, rid, ident):
    records = catalog.assessments(rid, ident)
    if not records:
        return {"记录": []}
    latest = records[0]
    result = {"记录": records}
    path = Path(latest["report"])
    if not path.is_file() or file_hash(path) != latest.get("report_sha256"):
        result["提示"] = "最近一份评测报告缺失或指纹发生变化。"
        return result
    report = load_json(path)
    if "results" not in report or "semantic_rubric" not in report:
        result["历史结论"] = {
            k: report[k]
            for k in (
                "status",
                "full_acceptance",
                "training_complete",
                "runner_stopped",
                "saved_replies",
                "complete_conversations",
            )
            if k in report
        }
        return result
    result["自动评测通过"] = report["quality_passed"]
    result["同协议对照"] = {k: v for k, v in report["comparison"].items() if k != "previous_semantic"}
    split = report.get("split") or "heldout"
    heldout = report["results"][split]["semantic"]
    result["分项通过数"] = heldout["passed"]
    failed = [c for c in heldout["details"] if any(c.get(k) is False for k in heldout["passed"])]
    result["失败样例"] = failed[:5]
    path = Path(latest.get("responses", {}).get(split, ""))
    if path.is_file():
        ids = {c["case_id"] for c in (failed or heldout["details"])[:3]}
        result["实际回答"] = [
            {k: r.get(k) for k in ("case_id", "turn", "messages", "text")}
            for r in read_rows(path)
            if r["case_id"] in ids
        ][:12]
    return result


def export_version(work, rid, ident):
    import yaml

    from .publishing import package

    selected = work.catalog.version(rid, ident, verify=True)
    from lf_tools.models import identify

    if identify(selected["base"]["path"])["sha256"] != selected["base"]["sha256"]:
        raise ValueError("导出底座或 tokenizer 与版本指纹不同。")
    scores = work.catalog.assessments(rid, ident)
    profile = work.catalog.role(rid)
    root = work.store.home / "exports" / rid / ident / uuid.uuid4().hex
    root.mkdir(parents=True)
    results = {"quality_passed": None, "results": {}, "gate": selected.get("status", "尚无评测")}
    acceptance = {"accepted": None}
    if scores:
        last = scores[0]
        report = Path(last["report"])
        if report.is_file() and last.get("report_sha256") == file_hash(report):
            value = load_json(report)
            if "results" in value and "gate" in value:
                results = value
            else:
                results["gate"] = last["status"]
            acceptance["accepted"] = last.get("user_accepted")
    native = {}
    if selected.get("recipe") and Path(selected["recipe"]).is_file():
        native = yaml.safe_load(Path(selected["recipe"]).read_text()) or {}
    cfg = load_json(Path(selected["adapter"]) / "adapter_config.json")
    native.update(
        lora_rank=cfg.get("r"), lora_alpha=cfg.get("lora_alpha"), template=selected["base"]["template"]
    )
    manifest = package(
        root,
        selected=selected,
        report=results,
        acceptance=acceptance,
        native=native,
        spec={
            "character": profile["name"],
            "world": profile["world"],
            "version": ident,
            "parent": selected.get("parent"),
            "dataset": selected.get("dataset"),
        },
    )
    return {
        "directory": str(root / "release"),
        "version": ident,
        "files": manifest["files"],
        "sha256": manifest["content_sha256"],
    }


def chat_version(work, rid, ident, messages):
    from .contracts import RunSpec

    selected = work.catalog.version(rid, ident, verify=True)
    from lf_tools.models import identify

    if identify(selected["base"]["path"])["sha256"] != selected["base"]["sha256"]:
        raise ValueError("聊天底座已改变。")
    spec = RunSpec(character=rid, model=selected["base"]["path"])
    return work.chat_selected(
        work.store.home / "model-chats" / rid / ident, selected, spec, selected.get("method"), messages
    )
