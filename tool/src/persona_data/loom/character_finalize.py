"""Versioned finalization of a completed, immutable generation run."""
import json
import shutil
from pathlib import Path

import yaml

from ..models import digest
from .character_archive import seal_directory
from .character_authorization import register_authorization, verify_production_admission
from .contracts import Recipe
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import Store, file_hash, write_json, write_rows, writer_lock

# These files verify/orchestrate finalization, including post-generation calibration.
# Training generation/prompts, evidence, quotas, teacher routing and Factory stay fixed.
FINALIZATION_FILES = {
    "persona-loom/src/persona_data/loom/audit_replay.py",
    "persona-loom/src/persona_data/loom/character_authorization.py",
    "persona-loom/src/persona_data/loom/character_build.py",
    "persona-loom/src/persona_data/loom/character_finalize.py",
    "persona-loom/src/persona_data/loom/character_archive.py",
    "persona-loom/src/persona_data/loom/character_training.py",
    "persona-loom/src/persona_data/loom/calibration.py",
    "persona-loom/src/persona_data/loom/calibration_coverage.py",
    "persona-loom/src/persona_data/loom/calibration_blind.py",
    "persona-loom/src/persona_data/loom/pilot_release.py",
    "persona-loom/src/persona_data/loom/cli.py",
}


def verify_finalization_inputs(previous, current):
    for key in set(previous) | set(current):
        if key != "source" and previous.get(key) != current.get(key):
            raise ValueError("Finalization cannot change generation input/runtime: " + key)
    changed = sorted(k for k in set(previous["source"]) | set(current["source"])
                     if previous["source"].get(k) != current["source"].get(k))
    if set(changed) - FINALIZATION_FILES:
        raise ValueError("Generation code changed; a new generation/pilot is required: "
                         + ", ".join(sorted(set(changed) - FINALIZATION_FILES)))
    return changed


def copy_immutable_tree(source, target):
    def files(root):
        return {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*") if p.is_file()}
    if target.exists():
        if files(source) != files(target):
            raise ValueError("Finalization source copy changed: " + str(target))
        return
    with artifact_stage(target) as stage:
        shutil.copytree(source, stage, dirs_exist_ok=True)


def finalize_character(workspace, config, recipe_path, teacher_config, factory_root, model, output,
                       authorization, evaluation_probes, source, *, fact_review=None,
                       resume=False, until="ready", reuse_finalization=None):
    from .character_build import finalize_stages, freeze_inputs, record_stage
    from .cli import teacher_at
    from .efficiency import configure
    from .efficiency_regression import verify_regression

    output, source, factory_root, model = map(lambda p: Path(p).resolve(),
                                              (output, source, factory_root, model))
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Finalization requires a separate versioned output directory")
    recipe = Recipe.model_validate(yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8")))
    if not recipe.production or until not in {"release", "ready"}:
        raise ValueError("Finalization starts after the completed production pilot/generation")
    verify_bundle(source / "snapshot")
    verify_bundle(source / "pilot")
    for suite in ("development", "heldout"):
        verify_bundle(source / "evaluation" / suite)
    previous = json.loads((source / "snapshot/binding.json").read_text())
    freeze_inputs(output, {"character": config, "recipe": recipe_path, "teacher": teacher_config,
                          "authorization": authorization, "evaluation-probes": evaluation_probes,
                          "fact-review": fact_review}, factory_root, model, resume=resume)
    current = json.loads((output / "snapshot/binding.json").read_text())
    changed = verify_finalization_inputs(previous, current)
    with writer_lock(workspace), Store(workspace) as store:
        records = [r for r in store.objects("accepted")
                   if r["plan"]["id"].startswith(recipe.id + ":")]
        total = sum(recipe.targets.values())
        checkpoint = store.get("production_checkpoint", recipe.id + ":" + str(total))
        if len(records) != total or checkpoint["dialogues"] != total:
            raise ValueError("Finalization requires the complete original generation checkpoint")
        gate = json.loads((source / "pilot-efficiency.json").read_text())
        if not gate["passed"] or gate != store.get("efficiency_gate", recipe.id):
            raise ValueError("Original pilot efficiency/quality gate is missing or stale")
        authorization_id = register_authorization(store, recipe, authorization)
        verify_production_admission(store, recipe, records)
        binding = {"kind": "character_generation_handoff_v1",
                   "generation_recipe_id": recipe.id,
                   "generation_recipe_sha256": digest(recipe.model_dump(mode="json")),
                   "generation_output": str(source),
                   "generation_snapshot_sha256": file_hash(source / "snapshot/manifest.json"),
                   "generation_pilot_sha256": file_hash(source / "pilot/manifest.json"),
                   "generation_gate_sha256": file_hash(source / "pilot-efficiency.json"),
                   "finalization_snapshot_sha256": file_hash(output / "snapshot/manifest.json"),
                   "changed_finalization_files": changed,
                   "records": {r["id"]: digest(r) for r in records},
                   "generation_calls_allowed": False, "formal_training_started": False}
        origin = output / "generation-origin"
        if origin.exists():
            verify_bundle(origin)
            if json.loads((origin / "binding.json").read_text()) != binding:
                raise ValueError("Sealed generation handoff changed")
        else:
            with artifact_stage(origin) as stage:
                write_json(stage / "binding.json", binding)
                write_rows(stage / "dialogues.jsonl", records)
                write_json(stage / "quality.json", checkpoint)
                shutil.copytree(source / "snapshot", stage / "snapshot")
                shutil.copyfile(source / "pilot-efficiency.json", stage / "pilot-efficiency.json")
                seal_directory(stage, "character_generation_handoff_v1")
        copy_immutable_tree(source / "pilot", output / "pilot")
        copy_immutable_tree(source / "evaluation", output / "evaluation")
        record_stage(store, recipe, "generation-handoff", "complete",
                     {"manifest_sha256": file_hash(origin / "manifest.json"),
                      "output": str(output), "generation_recipe_id": recipe.id})
        teacher = teacher_at(store, teacher_config)
        teacher.prompt_profile = recipe.optimization.prompt_profile
        configure(teacher, recipe, phase="expansion")
        if getattr(teacher, "efficiency", None):
            verify_regression(store, recipe)
        character = store.get("character", recipe.character_id)
        if reuse_finalization is not None:
            reuse_completed_finalization(Path(reuse_finalization).resolve(), output, recipe, records)
        return finalize_stages(store, teacher, recipe, character, records, output,
                               factory_root, model, authorization_id, until)


def reuse_completed_finalization(source, output, recipe, records):
    """Reuse verified post-generation artifacts; never a ready/GPU artifact or a verdict."""
    from .release import verify_release
    from .store import read_rows
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Finalization reuse requires a separate immutable source")
    verify_bundle(source / "snapshot")
    verify_bundle(source / "generation-origin")
    before = json.loads((source / "snapshot/binding.json").read_text())
    after = json.loads((output / "snapshot/binding.json").read_text())
    verify_finalization_inputs(before, after)
    hashes = {r["id"]: digest(r) for r in records}
    origin = json.loads((source / "generation-origin/binding.json").read_text())
    if origin["generation_recipe_sha256"] != digest(recipe.model_dump()) or origin["records"] != hashes:
        raise ValueError("Reused finalization has different generation records/recipe")
    manifest = verify_release(source / "release")
    actual = {r["id"]: digest(r) for r in read_rows(source / "release/dialogues.jsonl")}
    if not manifest.complete or manifest.recipe_sha256 != digest(recipe.model_dump()) or actual != hashes:
        raise ValueError("Reused release differs from the complete immutable dataset")
    binding = {"kind": "character_finalization_reuse_v1", "source": str(source),
               "source_snapshot_sha256": file_hash(source / "snapshot/manifest.json"),
               "release_manifest_sha256": file_hash(source / "release/manifest.json"),
               "records": hashes, "no_generation_or_admission_verdict_changed": True}
    copy_immutable_tree(source / "release", output / "release")
    if (source / "calibration").exists():
        verify_bundle(source / "calibration")
        calibration = json.loads((source / "calibration/binding.json").read_text())
        if (calibration["release_manifest_sha256"] != binding["release_manifest_sha256"]
                or calibration["recipe_sha256"] != digest(recipe.model_dump())):
            raise ValueError("Reused calibration belongs to another release/recipe")
        copy_immutable_tree(source / "calibration", output / "calibration")
        binding["calibration_manifest_sha256"] = file_hash(source / "calibration/manifest.json")
    evidence = output / "reuse-evidence"
    if evidence.exists():
        verify_bundle(evidence)
        if json.loads((evidence / "binding.json").read_text()) != binding:
            raise ValueError("Completed finalization reuse evidence changed")
    else:
        with artifact_stage(evidence) as stage:
            write_json(stage / "binding.json", binding)
            shutil.copytree(source / "snapshot", stage / "snapshot")
            seal_directory(stage, "character_finalization_reuse_v1")
