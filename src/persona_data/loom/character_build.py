"""Resumable character production orchestration using the existing generation pipeline."""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from ..models import digest, now
from .character_archive import archive_character, seal_directory
from .character_authorization import register_authorization
from .character_data_review import BlindJudgment, audit_input, audit_records, first_pass_report
from .character_production import check_production_records, fact_coverage
from .contracts import Recipe
from .pilot import preflight, progress, quota_slots
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import Store, file_hash, read_rows, write_json, write_rows, writer_lock


def production_status(store, recipe):
    events = [e for e in store.objects("build_event") if e["recipe_id"] == recipe.id]
    completed = {e["stage"] for e in events if e["status"] == "complete"}
    return {"stages": events, "quality_gaps": fact_coverage(store, recipe)["gaps"],
            "plannable": "sources" in completed, "data_qualified": {"release", "calibration"} <= completed,
            "ready_for_training": "ready" in completed, "model_validated": False,
            "failures": [e for e in events if e["status"] == "failed"]}


def record_stage(store, recipe, stage, status, detail):
    event = {"recipe_id": recipe.id, "stage": stage, "status": status, "detail": detail, "at": now()}
    store.put("build_event", digest(event), event)
    print(json.dumps(event, ensure_ascii=False), flush=True)


def freeze_inputs(output, inputs, factory_root, model, *, resume):
    root = Path(__file__).resolve().parents[3]
    sources = {"persona-loom/" + p.relative_to(root).as_posix(): p for p in (root / "src").rglob("*.py")}
    for p in (root / "src/persona_data/loom/vendor").rglob("*"):
        if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts:
            sources["persona-loom/" + p.relative_to(root).as_posix()] = p
    for directory in (root.parent, factory_root):
        for pattern in ("LICENSE*", "NOTICE*"):
            sources.update({directory.name + "/" + p.name: p for p in directory.glob(pattern) if p.is_file()})
    for prefix, directory in (("factory-project", factory_root / "project/src"), ("factory", factory_root / "src")):
        sources.update({prefix + "/" + p.relative_to(directory).as_posix(): p for p in directory.rglob("*.py")})
    for directory in (root, factory_root / "project/environments"):
        for pattern in ("*lock*", "pyproject.toml"):
            sources.update({"dependencies/" + p.name: p for p in directory.glob(pattern) if p.is_file()})
    inputs = {k: Path(v).resolve() for k, v in inputs.items() if v is not None}
    factory_python = factory_root / ".venv/bin/python"
    factory_runtime = None
    if factory_python.exists():
        factory_runtime = json.loads(subprocess.check_output([str(factory_python), "-c",
            "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version,"
            "'dependencies':sorted({d.metadata['Name']:d.version for d in m.distributions()}.items())}))"], text=True))
    binding = {"inputs": {k: file_hash(v) for k, v in inputs.items()},
               "source": {k: file_hash(v) for k, v in sources.items()},
               "factory_root": str(factory_root), "model": str(model), "python": sys.version,
               "model_files": {p.relative_to(model).as_posix(): file_hash(p) for p in sorted(model.rglob("*"))
                               if p.is_file() and p.suffix in {".json", ".safetensors", ".model", ".tiktoken", ".txt"}},
               "factory_runtime": factory_runtime,
               "dependencies": [list(pair) for pair in sorted(
                   {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}.items())]}
    snapshot = output / "snapshot"
    if snapshot.exists():
        if not resume:
            raise ValueError("Production already exists; use --resume to fill missing work")
        verify_bundle(snapshot)
        if json.loads((snapshot / "binding.json").read_text()) != binding:
            raise ValueError("Production inputs, code or dependencies changed; create a new version")
        return
    if resume and output.exists() and any(output.iterdir()):
        raise ValueError("Cannot resume an output without a sealed source snapshot")
    with artifact_stage(snapshot) as stage:
        for name, path in sources.items():
            dest = stage / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        for name, path in inputs.items():
            shutil.copyfile(path, stage / (name + path.suffix))
        write_json(stage / "binding.json", binding)
        seal_directory(stage, "character_production_snapshot_v1")


def reuse_source_cache(store, config_path, cache):
    from .character_prepare import CharacterPreparation
    config = CharacterPreparation.model_validate(yaml.safe_load(Path(config_path).read_text(encoding="utf-8")))
    target = store.root / "sources"
    target.mkdir(exist_ok=True)
    for source in config.sources:
        path = Path(cache) / "sources" / (source.id + ".json")
        if not path.exists():
            continue
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["source"] != source.model_dump(mode="json"):
            raise ValueError("Cached source configuration differs: " + source.id)
        for kind in ("raw", "text"):
            saved = path.parent / receipt[kind + "_file"]
            if saved.parent != path.parent or file_hash(saved) != receipt[kind + "_sha256"]:
                raise ValueError("Cached source changed: " + source.id)
        for name in (path.name, receipt["raw_file"], receipt["text_file"]):
            dest = target / name
            if dest.exists() and file_hash(dest) != file_hash(path.parent / name):
                raise ValueError("Existing source cannot be overwritten")
            if not dest.exists():
                shutil.copyfile(path.parent / name, dest)


def delegate_pilot(store, teacher, recipe, output, authorization_id, records):
    from .character_review import import_samples, sample_bundle
    report = first_pass_report(store, recipe, records)
    if report["first_pass"] < recipe.production.pilot_first_pass_minimum:
        raise ValueError(f"Pilot first-pass gate: {report['first_pass']}/12; minimum is 10. New version required.")
    if not (output / "pilot").exists():
        sample_bundle(store, recipe, output / "pilot")
    verify_bundle(output / "pilot")
    reviews = audit_records(store, teacher, recipe, records, authorization_id)
    draft = {"binding": json.loads((output / "pilot/binding.json").read_text()), "labels": {
        "samples:" + r["record_id"]: {"accepted": r["accepted"], "reason": r["reason"]} for r in reviews}}
    draft_path = output / "pilot-agent-labels.json"
    if draft_path.exists() and json.loads(draft_path.read_text()) != draft:
        raise ValueError("Pilot audit draft changed")
    if not draft_path.exists():
        write_json(draft_path, draft)
    result = import_samples(store, recipe, output / "pilot", draft_path,
                            reviewer="agent", authorization_id=authorization_id)
    if not result["approved"]:
        raise ValueError("Pilot has unresolved delegated rejections")
    return {**result, **report}


def delegate_calibration(store, teacher, recipe, output, authorization_id, records):
    from .calibration import import_calibration
    from .character import character_for
    character = character_for(store, recipe=recipe)
    bundle = output / "calibration"
    verify_bundle(bundle)
    pairs = read_rows(bundle / "blind-pairs.jsonl")
    mappings = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
    originals = {r["id"]: r for r in records}
    if getattr(teacher, "efficiency", None):
        from .calibration_blind import judge_blind_pairs
        labels = judge_blind_pairs(store, teacher, recipe, character, pairs, mappings, originals, authorization_id)
        if labels != judge_blind_pairs(store, teacher, recipe, character, pairs, mappings, originals,
                                       authorization_id, verify_only=True):
            raise ValueError("Blind labels differ from independent recorded-call replay")
        proof = {"calibration_manifest_sha256": file_hash(bundle / "manifest.json"),
                 "authorization_id": authorization_id, "recipe_sha256": digest(recipe.model_dump()),
                 "labels_sha256": digest(labels), "pairs": len(labels),
                 "method": "per_pair_replay_of_losslessly_pooled_same_model_batches",
                 "independent_model": False, "human_review": False, "passed": True}
        store.put("calibration_blind_verification", digest(proof), proof)
    else:
        labels = []
        for pair in pairs:
            mapping = mappings[pair["id"]]
            original = originals[mapping["record_id"]]
            context = audit_input(store, character, original)
            # Only past history and unlabelled A/B are sent. No origin map or previous verdict.
            context.pop("messages")
            context.pop("style_view")
            masked = {}
            for key in ("A", "B"):
                text = pair[key]
                for marker in (character.name, *character.aliases, character.default_interlocutor):
                    text = text.replace(marker, "")
                masked[key] = text
            inputs = {**context, "history": pair["history"], "A": pair["A"], "B": pair["B"], "masked_style": masked}
            judgment, call, prompt = teacher.call("character_delegated_blind_v1",
                "根据原文证据独立比较两条回复，来源未知。仅从masked_style比较人物风格，完整A/B和history核查事实、"
                "行为、记忆与关系。未知不编造，不凭博士称呼或姓名判人物感。分别判定A/B是否合格；纯功能任务"
                "中性允许但不是人物风格胜利。给出胜负和具体理由。不要推断哪个是原样本，不参考先前裁判。",
                inputs, BlindJudgment)
            store.put("character_blind_review", call, {"call_id": call, "prompt_sha256": prompt,
                "input_sha256": digest(inputs), "pair_sha256": digest(pair), "reviewer": "agent",
                "authorization_id": authorization_id, "independent_model": False, **judgment.model_dump()})
            original_side = "A" if mapping["A"] == "original" else "B"
            labels.append({**pair, "winner": judgment.winner, "reason": judgment.reason,
                           "original_accepted": getattr(judgment, original_side + "_qualified")})
    selected = read_rows(bundle / "multi-turn.jsonl")
    reviews = audit_records(store, teacher, recipe, [originals[r["id"]] for r in selected], authorization_id,
                            audit_round="final_complete_multiturn")
    by_id = {r["record_id"]: r for r in reviews}
    multi = [{**r, "accepted": by_id[r["id"]]["accepted"], "reason": by_id[r["id"]]["reason"]} for r in selected]
    target = output / "calibration-agent"
    if not target.exists():
        with artifact_stage(target) as stage:
            write_rows(stage / "pairs.jsonl", labels)
            write_rows(stage / "multi.jsonl", multi)
            seal_directory(stage, "delegated_calibration_labels_v1", authorization_id=authorization_id,
                           calibration_manifest_sha256=file_hash(bundle / "manifest.json"))
    verify_bundle(target)
    result = import_calibration(store, bundle, target / "pairs.jsonl", target / "multi.jsonl", True,
                                reviewer="agent", authorization_id=authorization_id)
    if not result["approved_for_expansion"]:
        raise ValueError("Calibration contains an unqualified original or multi-turn rejection")
    return result


def factory_check(factory_root, config, output, command, dependency=None):
    """Only three supporting commands are permitted; no formal training entry exists here."""
    if command not in {"import", "prepare", "preflight"}:
        raise ValueError("Unsupported Factory build operation")
    completed = sorted(output.glob("factory-" + command + "-*/manifest.json"))
    if completed:
        verify_bundle(completed[-1].parent)
        return completed[-1].parent
    attempts = list(output.glob("factory-" + command + "-*"))
    if command == "preflight" and attempts:
        raise ValueError("A previous GPU preflight did not seal successfully; do not start a second optimizer step")
    target = output / f"factory-{command}-{len(attempts) + 1:02d}"
    args = [str(factory_root / ".venv/bin/python"), "-m", "lf_tools.cli"]
    args += ["data", "import"] if command == "import" else [command]
    args += ["--config", str(config), "--output", str(target)]
    if dependency:
        args += ["--dataset" if command == "prepare" else "--prepared", str(dependency)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((
        str(factory_root / "project/src"), str(Path(__file__).resolve().parents[2]),
        str(factory_root / "src")))}
    with (output / (target.name + ".log")).open("a", encoding="utf-8") as log:
        subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify_bundle(target)
    return target


def build_character(workspace, config, recipe_path, teacher_config, factory_root, model, output, authorization,
                    evaluation_probes, *, source_cache=None, fact_review=None, resume=False, until="ready",
                    finalize_from=None, reuse_finalization=None):
    if finalize_from is not None:
        from .character_finalize import finalize_character
        return finalize_character(workspace, config, recipe_path, teacher_config, factory_root, model,
                                  output, authorization, evaluation_probes, finalize_from,
                                  fact_review=fact_review, resume=resume, until=until,
                            reuse_finalization=reuse_finalization)
    if reuse_finalization is not None:
        raise ValueError("reuse-finalization requires finalize-from")
    from .calibration import prepare_calibration
    from .character_evaluation import freeze_character_suites
    from .character_prepare import prepare_character
    from .character_training import write_experiments
    from .cli import teacher_at
    from .generation import generate
    from .planning_runner import run_planning
    from .release import publish, verify_release
    from .tokenization import FactoryCounter
    recipe = Recipe.model_validate(yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8")))
    if not recipe.production or until not in {"pilot", "release", "ready"}:
        raise ValueError("Explicit production policy and a valid stopping stage are required")
    output, factory_root, model = map(lambda p: Path(p).resolve(), (output, factory_root, model))
    if Path(recipe.pilot.reserved_suite).resolve() != output / "evaluation/heldout":
        raise ValueError("Production evaluation must be frozen inside this build before generation")
    freeze_inputs(output, {"character": config, "recipe": recipe_path, "teacher": teacher_config,
                          "authorization": authorization, "evaluation-probes": evaluation_probes, "fact-review": fact_review},
                  factory_root, model, resume=resume)
    with writer_lock(workspace), Store(workspace) as store:
        stage = "sources"
        try:
            if source_cache:
                reuse_source_cache(store, config, source_cache)
            preparation = prepare_character(store, config)
            if not preparation["ready"]:
                raise ValueError("Source preparation incomplete: " + json.dumps(preparation["pending_selections"], ensure_ascii=False))
            store.put("recipe", recipe.id, recipe)
            if fact_review:
                facts = json.loads(Path(fact_review).read_text(encoding="utf-8"))
                if (facts["recipe_sha256"] != digest(recipe.model_dump(mode="json"))
                        or facts["character_sha256"] != preparation["character_sha256"]):
                    raise ValueError("Fact curation belongs to another production version")
                store.put("character_fact_review", digest(facts), facts)
            authorization_id = register_authorization(store, recipe, authorization)
            if not (output / "evaluation").exists():
                freeze_character_suites(store, recipe.character_id, output / "evaluation", evaluation_probes)
            check = preflight(store, recipe)
            if not check["ready"]:
                raise ValueError("Source/evidence gaps: " + json.dumps(check["gaps"], ensure_ascii=False))
            record_stage(store, recipe, stage, "complete", fact_coverage(store, recipe))
            teacher = teacher_at(store, teacher_config)
            teacher.prompt_profile = recipe.optimization.prompt_profile
            from .efficiency import configure
            configure(teacher, recipe)
            if getattr(teacher, "efficiency", None):
                from .efficiency_regression import verify_regression
                verify_regression(store, recipe)
            character = store.get("character", recipe.character_id)
            slots = quota_slots(recipe)
            total = sum(recipe.targets.values())
            milestones = sorted({12, min(60, total), min(180, total), total})
            for target in milestones:
                stage = "pilot" if target == 12 else f"batch-{target}"
                ids = {s["id"] for s in slots[:target]}
                planned = {p["id"] for p in store.objects("plan")}
                if getattr(teacher, "efficiency", None):
                    configure(teacher, recipe, phase="pilot" if target == 12 else "expansion")
                    from .efficient_execution import run_production_queue
                    with FactoryCounter(factory_root / ".venv/bin/python", model) as counter:
                        run_production_queue(store, teacher, recipe, character["persona_id"], target, counter)
                elif ids - planned:
                    result = run_planning(store, teacher, recipe, 3, len(ids - planned), character["persona_id"])
                    if ids - {p["id"] for p in store.objects("plan")}:
                        raise ValueError("Production planning incomplete: " + json.dumps(result, ensure_ascii=False))
                if ids - {r["plan"]["id"] for r in store.objects("accepted")}:
                    with FactoryCounter(factory_root / ".venv/bin/python", model) as counter:
                        generate(store, teacher, recipe, character["persona_id"], None, None,
                                 max_new=target, count_messages=counter, concurrency=3, max_inflight=3, resume=True)
                records = [r for r in store.objects("accepted") if r["plan"]["id"] in ids]
                if len(records) != target:
                    raise ValueError(f"{stage}: {len(records)}/{target} qualified; rejected attempts retained")
                check_production_records(store, recipe, records, complete=target == total)
                if target == 12:
                    report = delegate_pilot(store, teacher, recipe, output, authorization_id, records)
                    if getattr(teacher, "efficiency", None):
                        from .efficiency import pilot_efficiency_report
                        efficiency = pilot_efficiency_report(store, teacher, records)
                        store.put("efficiency_gate", recipe.id, efficiency)
                        write_json(output / "pilot-efficiency.json", efficiency)
                        if not efficiency["passed"]:
                            raise ValueError("Pilot efficiency gate failed: " + json.dumps(efficiency, ensure_ascii=False))
                else:
                    reviews = audit_records(store, teacher, recipe, records, authorization_id)
                    if not all(r["accepted"] for r in reviews):
                        raise ValueError("Unresolved delegated dataset rejection; create revised candidate version")
                    report = first_pass_report(store, recipe, records)
                store.put("production_checkpoint", recipe.id + ":" + str(target), report)
                record_stage(store, recipe, stage, "complete", report)
                if target == 12 and until == "pilot":
                    return production_status(store, recipe)
            stage = "finalization"
            return finalize_stages(store, teacher, recipe, character, records, output,
                                   factory_root, model, authorization_id, until)
        except Exception as exc:
            record_stage(store, recipe, stage, "failed", {"type": type(exc).__name__, "reason": str(exc)})
            raise


def finalize_stages(store, teacher, recipe, character, records, output, factory_root, model,
                    authorization_id, until):
    """Shared post-generation path; no plan or generation entry is invoked."""
    from .calibration import prepare_calibration
    from .character_training import write_experiments
    from .release import publish, verify_release
    total = sum(recipe.targets.values())
    try:
        stage = "release"
        release = output / "release"
        if not release.exists():
            publish(store, recipe, character["persona_id"], release,
                    factory_python=factory_root / ".venv/bin/python", model=model)
        verify_release(release)
        record_stage(store, recipe, stage, "complete", {"manifest_sha256": file_hash(release / "manifest.json")})
        stage = "calibration"
        if not (output / "calibration").exists():
            result = prepare_calibration(store, teacher, recipe, output / "calibration", release=release,
                                          concurrency=3, max_inflight=3, resume=True)
            if not result["complete"]:
                raise ValueError("Calibration generation incomplete")
            seal_directory(output / "calibration", "character_production_calibration_v1")
        calibration = delegate_calibration(store, teacher, recipe, output, authorization_id, records)
        record_stage(store, recipe, stage, "complete", {"id": calibration["id"]})
        experiments = output / "experiments"
        if not experiments.exists():
            write_experiments(store, recipe, factory_root, model, experiments,
                              release=release, calibration_id=calibration["id"])
        verify_bundle(experiments)
        stage = "archive"
        if not (output / "archives").exists():
            archive_character(store, recipe, release, experiments, output, output / "archives", calibration["id"])
        verify_bundle(output / "archives")
        record_stage(store, recipe, stage, "complete", {"manifest_sha256": file_hash(output / "archives/manifest.json")})
        if until == "release":
            return production_status(store, recipe)
        stage = "factory"
        data = factory_check(factory_root, experiments / "sft.yaml", output, "import")
        prepared = factory_check(factory_root, experiments / "sft.yaml", output, "prepare", data)
        checked = factory_check(factory_root, experiments / "sft.yaml", output, "preflight", prepared)
        labels = json.loads((prepared / "labels.json").read_text())
        result = json.loads((checked / "preflight-result.json").read_text())
        state = json.loads((checked / "preflight-adapter/trainer_state.json").read_text())
        losses = [value for item in state.get("log_history", []) for key, value in item.items()
                  if key in {"loss", "train_loss"}]
        from .store import factory_digest
        prepared_binding = json.loads((prepared / "binding.json").read_text())
        imported_sources = json.loads((data / "sources.json").read_text())
        if (not labels["passed"] or not labels["no_truncation"] or labels["template_default_system"]
                or labels["counts"] != recipe.targets or len(labels["rows"]) != total
                or any(r.get("system") or r.get("student_system_mode") != "empty"
                       or r["supervision"] != "all_assistant" for r in labels["rows"])
                or result["optimizer_steps"] != 1 or result["actual_quantization_bit"] != 4
                or not result["within_memory_budget"] or not math.isfinite(result["loss"])
                or not losses or not all(math.isfinite(v) for v in losses)
                or imported_sources[0]["sha256"] != file_hash(release / "records.jsonl")
                or prepared_binding["dataset_manifest"] != factory_digest(verify_bundle(data))
                or verify_bundle(checked)["preparation_sha256"] != factory_digest(verify_bundle(prepared))):
            raise ValueError("Actual Factory label/GPU checks did not qualify")
        ready = {"kind": "character_ready_for_training_v1", "recipe_sha256": digest(recipe.model_dump()),
                 "status": "ready_for_training", "formal_training_started": False, "model_validated": False,
                 "artifacts": {str(p.relative_to(output)): file_hash(p / "manifest.json") for p in
                    (output / "snapshot", output / "pilot", release, output / "calibration", experiments,
                     output / "archives", data, prepared, checked)}, "gpu": result}
        if (output / "generation-origin").exists():
            ready["artifacts"]["generation-origin"] = file_hash(output / "generation-origin/manifest.json")
        if not (output / "ready").exists():
            with artifact_stage(output / "ready") as dest:
                write_json(dest / "receipt.json", ready)
                seal_directory(dest, "character_training_ready_v1")
        verify_bundle(output / "ready")
        record_stage(store, recipe, "ready", "complete", ready)
        return {**progress(store, recipe, persist=False), **production_status(store, recipe)}
    except Exception as exc:
        record_stage(store, recipe, stage, "failed", {"type": type(exc).__name__, "reason": str(exc)})
        raise
