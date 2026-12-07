"""Index known frozen receipts without modifying original releases or inferring lineage from names."""

import json
from pathlib import Path

from lf_tools.models import identify
from lf_tools.paths import recorded_path
from persona_data.loom.store import file_hash
from persona_data.models import digest

from .catalog import adapter_files, from_training, load_json, put_assessment, put_version
from .contracts import StageResult, assets_root, project_root
from .datasets import describe, put_dataset, run_dataset


def legacy_dataset(pointer, folder):
    source = folder / "release"
    receipt = folder / "ready/receipt.json"
    if file_hash(receipt) != pointer["ready_receipt_sha256"]:
        raise ValueError("阿米娅 ready 回执指纹不符。")
    ready = load_json(receipt)
    manifest = load_json(source / "manifest.json")
    if ready["status"] != "ready_for_training" or ready["artifacts"]["release"] != file_hash(
        source / "manifest.json"
    ):
        raise ValueError("release 与已审核 ready 回执不同。")
    paths = {
        k: source / name
        for k, name in {
            "records": "records.jsonl",
            "dialogues": "dialogues.jsonl",
            "character": "character.json",
            "splits": "source-splits.json",
            "reviews": "turn-reviews.jsonl",
            "evidence": "evidence.jsonl",
        }.items()
    }
    for p in paths.values():
        if file_hash(p) != manifest["files"].get(p.name):
            raise ValueError(f"历史数据清单不符 {p.name}")
    character = load_json(paths["character"])
    if character["character_id"] != "amiya":
        raise ValueError("角色包归属不符。")
    for split in ("development", "heldout"):
        p = folder / "evaluation" / split / "cases.jsonl"
        if file_hash(p) != load_json(p.parent / "manifest.json")["files"][p.name]:
            raise ValueError("冻结题集内容改变。")
        paths[split] = p
    return describe("amiya", pointer["delivery_version"], paths, [character["id"]], file_hash(receipt))


def indexed_adapter(role, name, path, base, expected, receipt, status, **extra):
    path = recorded_path(path)
    missing = [n for n in ("adapter_config.json", "adapter_model.safetensors") if not (path / n).is_file()]
    files = {} if missing else adapter_files(path)
    for n, h in expected.items():
        if files.get(n) != h and n not in missing:
            missing.append(n + " 指纹不符")
    if not Path(base["path"]).joinpath("config.json").is_file():
        missing.append("底座 config.json")
    return {
        "id": digest([role, name, base["sha256"], expected])[:32],
        "role": role,
        "name": name,
        "base": base,
        "adapter": str(path),
        "files": expected,
        "missing": missing,
        "parent": None,
        "status": status,
        "created": extra.pop("created", ""),
        "dataset": "",
        "source": str(receipt),
        **extra,
    }


def import_history(catalog, *, assets=None, repo=None, run_store=None):
    assets, repo = Path(assets or assets_root()), Path(repo or project_root())
    source_store = run_store or catalog.store
    skipped, versions, scores, datasets = [], [], [], []
    parents = {}
    for run in sorted((assets / "artifacts/runs").glob("*")):
        role = next((k for k in ("isekaijoucho", "amiya") if run.name.startswith(k + "-")), None)
        if not role or not (run / "binding.json").is_file():
            continue
        binding = load_json(run / "binding.json")
        base = {
            **binding["base"],
            "template": binding["configuration"]["training"].get("template", "qwen3_5"),
            "revision": None,
            "repo_id": None,
        }
        base["path"] = str(recorded_path(base["path"]))
        manifest = run / "manifest.json"
        files = load_json(manifest).get("files", {}) if manifest.is_file() else {}
        wanted = {
            k.removeprefix("adapter/"): h
            for k, h in files.items()
            if k in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors")
        }
        config = binding["configuration"]["training"]
        v = indexed_adapter(
            role,
            run.name,
            run / "adapter",
            base,
            wanted,
            manifest,
            "历史训练完成" if wanted else "缺少正式训练清单",
            recipe=binding["configuration"]["experiment"].get("training"),
            method="qlora" if config.get("quantization_bit") else "lora",
        )
        if not wanted:
            v["missing"].append("训练清单或权重指纹")
        if binding.get("parent"):
            parents[v["id"]] = binding["parent"]
        versions.append(v)
    pointer = repo / "presets/legacy-factory/state/current-model.json"
    current = None
    if pointer.is_file():
        p = load_json(pointer)
        path = assets / Path(p["base_model_path"]).relative_to("llm-training-assets")
        matching = next(
            (v["base"] for v in versions if Path(v["base"]["path"]).resolve() == path.resolve()), None
        )
        if matching is None:
            matching = (
                {**identify(path), "template": "qwen3_5", "revision": None, "repo_id": None}
                if path.is_dir()
                else {
                    "path": str(path),
                    "sha256": "missing-" + digest(str(path)),
                    "template": "qwen3_5",
                    "revision": None,
                    "repo_id": None,
                }
            )
        current = indexed_adapter(
            "isekaijoucho",
            p["version"],
            assets / Path(p["adapter_path"]).relative_to("llm-training-assets"),
            matching,
            {
                "adapter_model.safetensors": p["adapter_sha256"],
                "adapter_config.json": p["adapter_config_sha256"],
            },
            pointer,
            "当前使用指针",
            created=p["updated_at"],
            conclusion=p.get("promotion_basis"),
        )
        versions.append(current)
    for file in sorted((assets / "artifacts/releases").glob("isekaijoucho-*/model-binding.json")):
        b = load_json(file)
        adapter = b.get("adapter")
        if not adapter or not b.get("base"):
            skipped.append({"source": str(file), "reason": "缺少 adapter/base 登记"})
            continue
        folder = file.parent
        path = folder / "model/adapter"
        if not path.is_dir():
            path = recorded_path(adapter["path"])
        report = folder / "report.json"
        conclusion = load_json(report) if report.exists() else {}
        base = {**b["base"], "template": "qwen3_5", "revision": None, "repo_id": None}
        v = indexed_adapter(
            "isekaijoucho",
            folder.name,
            path,
            base,
            {
                k: h
                for k, h in adapter.get("files", {}).items()
                if k in ("adapter_model.safetensors", "adapter_config.json")
            },
            file,
            conclusion.get("status", "历史预览／诊断"),
            created=conclusion.get("at", ""),
            report=str(report),
            selection=b.get("selection", {}).get("label"),
        )
        versions.append(v)
        if report.exists():
            scores.append(
                {
                    "id": digest([v["id"], file_hash(report)]),
                    "role": v["role"],
                    "version": v["id"],
                    "created": v["created"],
                    "status": v["status"],
                    "report": str(report),
                    "report_sha256": file_hash(report),
                    "regression": True,
                }
            )
    pointer = repo / "workspace/amiya-production-current.json"
    if pointer.is_file():
        p = load_json(pointer)
        try:
            ds = legacy_dataset(p, repo / "workspace" / p["delivery_version"])
            datasets.append(ds)
        except (OSError, ValueError, KeyError) as exc:
            ds = None
            skipped.append({"source": str(pointer), "reason": str(exc)})
        v = next((v for v in versions if v["role"] == "amiya" and v["name"] == p["version"]), None)
        if v and p.get("state") == "formal_training_complete_evaluation_stopped_by_user":
            v.update(status="训练完成、评测由用户停止", dataset=ds["id"] if ds else "")
            stop = Path(p["evaluation_stop_receipt"])
            scores.append(
                {
                    "id": digest([v["id"], "user-stop"]),
                    "role": "amiya",
                    "version": v["id"],
                    "created": p["updated_at"],
                    "status": v["status"],
                    "quality_passed": None,
                    "regression": True,
                    "report": str(stop),
                    "report_sha256": file_hash(stop) if stop.exists() else None,
                    "saved_replies": p.get("evaluation_saved_replies"),
                }
            )
    for v in versions:
        proof = parents.get(v["id"])
        if not proof:
            continue
        candidates = [
            other
            for other in versions
            if other["id"] != v["id"]
            and other["role"] == v["role"]
            and other["base"]["sha256"] == v["base"]["sha256"]
            and other["files"]
            and all(proof["files"].get(k) == h for k, h in other["files"].items())
        ]
        exact = [
            other
            for other in candidates
            if recorded_path(proof["path"]).resolve() == Path(other["adapter"]).resolve()
        ]
        matches = exact or candidates
        if len(matches) == 1:
            v["parent"] = matches[0]["id"]
        v["parent_receipt"] = {"path": proof["path"], "sha256": proof["sha256"]}
    run_entries(catalog, source_store, versions, scores, datasets, skipped)
    with catalog.store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        for ds in datasets:
            put_dataset(db, ds)
        for v in versions:
            put_version(db, v)
            if v.get("source") and not v.get("run_id"):
                db.execute(
                    "UPDATE versions SET payload=? WHERE id=?", (json.dumps(v, ensure_ascii=False), v["id"])
                )
        for score in scores:
            put_assessment(db, score)
        if current and not current["missing"]:
            db.execute(
                "INSERT OR IGNORE INTO favorites VALUES(?,?,?)",
                (current["role"], current["base"]["sha256"], current["id"]),
            )
    return {
        "versions": len({v["id"] for v in versions}),
        "datasets": len({d["id"] for d in datasets}),
        "assessments": len({s["id"] for s in scores}),
        "skipped": skipped,
    }


def run_entries(catalog, source_store, versions, scores, datasets, skipped):
    # Original workbench runs may reference shared prepared/train receipts in earlier revisions.
    from .catalog import Catalog
    from .model_actions import assessment

    source_catalog = catalog if source_store is catalog.store else Catalog(source_store)
    for row in reversed(source_store.list()):
        row = source_store.get(row["id"])
        try:
            dsid = row["spec"].get("dataset_id", "")
            if "dataset" in row["approvals"] and not dsid:
                saved = row["results"]["dataset"]
                if (
                    source_store.fingerprint(row["id"], StageResult.model_validate(saved["result"]))
                    != row["approvals"]["dataset"]["fingerprint"]
                ):
                    raise ValueError("已确认数据指纹不符")
                ds = run_dataset(source_catalog, row, saved["fingerprint"])
                datasets.append(ds)
                dsid = ds["id"]
            if "train" in row["approvals"]:
                v = from_training(source_catalog, row, allow_missing=True)
                v["dataset"] = dsid
                versions.append(v)
            if "evaluate" in row["results"]:
                scores.append(assessment(source_catalog, row))
        except (ValueError, OSError, KeyError) as exc:
            skipped.append({"source": row["id"], "reason": str(exc)})


def import_workspace(catalog, home):
    """Bring approved runs and their immutable data into a different local catalog."""
    from .catalog import Catalog
    from .datasets import checked_paths
    from .state import RunStore

    source = Path(home).resolve()
    if not (source / "runs.sqlite").is_file():
        raise ValueError("没有找到来源工作区的 runs.sqlite。")
    origin = Catalog(RunStore(source))
    versions, scores, datasets, skipped = [], [], [], []
    run_entries(catalog, origin.store, versions, scores, datasets, skipped)
    referenced = {(v["role"], v["dataset"]) for v in versions if v.get("dataset")}
    referenced.update((s["role"], s["dataset"]) for s in scores if s.get("dataset"))
    for role, ident in referenced:
        ds = origin.dataset(role, ident)
        with checked_paths(ds):
            datasets.append(ds)
    branches = {}
    for v in versions:
        profile = origin.role(v["role"])
        catalog.resolve_role(profile["name"], profile["world"], create=True)
        key = (v["role"], v["base"]["sha256"])
        if key not in branches:
            branches[key] = origin.branches(*key)
    with catalog.store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        for ds in datasets:
            put_dataset(db, ds)
        for v in versions:
            put_version(db, v)
        for score in scores:
            put_assessment(db, score)
        known = {v["id"] for v in versions}
        for (rid, base), names in branches.items():
            for name, ident in names.items():
                if ident in known:
                    db.execute("INSERT OR IGNORE INTO branches VALUES(?,?,?,?)", (rid, base, name, ident))
    return {
        "versions": [v["id"] for v in versions],
        "datasets": sorted({d["id"] for d in datasets}),
        "assessments": [s["id"] for s in scores],
        "skipped": skipped,
    }
