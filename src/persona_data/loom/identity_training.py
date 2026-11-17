"""Matched fresh-base and v9-continuation SFT; configuration only, never launch."""
import json
from pathlib import Path

import yaml

from ..models import digest
from .contracts import DialogueRecord, Recipe
from .pilot_diagnostic import artifact_stage
from .release import factory_rows, supervision_statistics, verify_release
from .store import file_hash, read_rows, write_json
from .training import native_recipe

V9_TARGETS = {"out_proj", "v_proj", "down_proj", "in_proj_a", "up_proj", "q_proj", "in_proj_qkv",
              "k_proj", "o_proj", "gate_proj", "in_proj_z", "in_proj_b"}


def matched_recipes(model, runs, parent):
    parent = Path(parent).resolve()
    adapter = json.loads((parent / "adapter_config.json").read_text(encoding="utf-8"))
    if (adapter.get("r") != 8 or adapter.get("lora_alpha") != 16 or adapter.get("lora_dropout") != .05
            or set(adapter.get("target_modules", [])) != V9_TARGETS):
        raise ValueError("The comparison requires the verified v9 rank-8 adapter configuration")
    result = {}
    for name in ("fresh-base", "continue-v9"):
        config = native_recipe(model, Path(runs) / name, parent=parent if name == "continue-v9" else None,
                               stage="sft")
        config.update(lora_rank=8, lora_alpha=16, lora_target=",".join(sorted(V9_TARGETS)), default_system="")
        # No optimizer state is resumed, even on the continuation branch.
        result[name] = config
    return result


def write_experiments(store, release, factory_root, model, suite, output, calibration_id, parent, *, heldout_suite):
    release, factory_root, model, suite, output, parent, heldout_suite = map(
        lambda p: Path(p).resolve(), (release, factory_root, model, suite, output, parent, heldout_suite))
    manifest = verify_release(release)
    recipe = Recipe.model_validate_json((release / "recipe.json").read_text(encoding="utf-8"))
    if not recipe.input_policy or not manifest.complete or recipe.targets != {"train": 300, "validation": 60}:
        raise ValueError("Matched SFT requires a complete 300/60 no_identity_v1 release")
    calibration = store.get("calibration", calibration_id)
    if (not calibration["approved_for_expansion"]
            or calibration["binding"].get("recipe_sha256") != digest(recipe.model_dump())
            or calibration["binding"].get("release_manifest_sha256") != file_hash(release / "manifest.json")
            or calibration["binding"].get("behavior_sha256") != manifest.behavior_sha256):
        raise ValueError("Human calibration must bind this new recipe and behavior; old approval cannot be reused")
    from .identity_evaluation import verify_suite
    definition = verify_suite(suite)
    if definition["purpose"] != "development":
        raise ValueError("Route/checkpoint selection must use development cases, never heldout cases")
    heldout = verify_suite(heldout_suite)
    if (heldout["purpose"] != "heldout" or heldout["counterpart_sha256"] != file_hash(suite / "manifest.json")
            or heldout["regression_sha256"] != definition["regression_sha256"]
            or definition["behavior_sha256"] != heldout["behavior_sha256"]
            or definition["behavior_sha256"] != manifest.behavior_sha256):
        raise ValueError("Prepare matched development and heldout suites for this behavior before training")
    if Path(recipe.pilot.reserved_suite).resolve() != heldout_suite:
        raise ValueError("Training recipe must reserve this heldout suite")
    records = [DialogueRecord.model_validate(r) for r in read_rows(release / "dialogues.jsonl")]
    rows = [row for r in records for row in factory_rows(r)]
    if any(row.get("input_policy") != "no_identity_v1" for row in rows):
        raise ValueError("Every training sequence must preserve the new student input policy")
    supervision = supervision_statistics(records)
    if any(not supervision["by_split"].get(split, {}).get("supervised_continuations") for split in recipe.targets):
        raise ValueError("Both splits need supervised multi-turn continuations")
    runs = factory_root.parent / "llm-training-assets/artifacts/runs" / manifest.id
    configs = matched_recipes(model, runs, parent)
    from lf_tools.models import identify_adapter
    parent_identity = identify_adapter(parent)
    documents = {}

    def save(name, value):
        documents[name] = value

    save("runtime.yaml", {"factory_root": str(factory_root), "training_python": str(factory_root / ".venv/bin/python"),
                          "gpu_lock": str(factory_root.parent / "llm-training-assets/artifacts/gpu.lock"),
                          "tracking": "none"})
    save("data.yaml", {"name": manifest.id, "stage": "sft", "input_policy": "no_identity_v1", "seed": 42,
                       "sources": [{"path": str(release / "records.jsonl"), "format": "persona_records",
                                    "kind": "synthetic", "provenance": str(release / "manifest.json")}],
                       "targets": {split: sum(r["split"] == split for r in rows) for split in recipe.targets}})
    evaluations = evaluation_configs(suite, heldout_suite, parent_identity["sha256"])
    for name, value in evaluations.items():
        save(name + ".evaluation.yaml", value)
    for name, config in configs.items():
        save(name + ".native.yaml", config)
        experiment = {"name": manifest.id + "-" + name,
                      "workspace": str(factory_root.parent / "llm-training-assets/artifacts"),
                      "runtime": "runtime.yaml", "data": "data.yaml", "training": name + ".native.yaml",
                      "evaluation": "development-primary.evaluation.yaml"}
        save(name + ".yaml", experiment)
        for key in evaluations:
            if key.startswith("v9-baseline-") and name != "fresh-base":
                continue
            filename = key if key.startswith("v9-baseline-") else name + "." + key
            save(filename + ".yaml", {**experiment, "evaluation": key + ".evaluation.yaml"})
    binding = {
        "input_policy": "no_identity_v1", "release_manifest_sha256": file_hash(release / "manifest.json"),
        "suite_manifest_sha256": file_hash(suite / "manifest.json"), "calibration_sha256": digest(calibration),
        "heldout_manifest_sha256": file_hash(heldout_suite / "manifest.json"),
        "parent_adapter_sha256": parent_identity["sha256"],
        "parent_config_sha256": file_hash(parent / "adapter_config.json"),
        "parent_weights_sha256": file_hash(parent / "adapter_model.safetensors"),
        "multi_turn_supervision": supervision, "fresh_optimizer_both_routes": True,
        "baseline_versions": ["base", "v9"],
        "selection": ["identity", "body_persona", "knowledge_and_memory", "validation_loss", "prefer_continue_v9_on_tie"],
        "status": "prepared_configs_only_requires_factory_binding_labels_and_longest_sequence_preflight"}
    with artifact_stage(output) as stage:
        for name, value in documents.items():
            (stage / name).write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(stage / "binding.json", binding)
        write_json(stage / "manifest.json", {"kind": "no_identity_experiments_v1",
                                             "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "experiments": [name + ".yaml" for name in configs],
            "status": "prepared_configs_only"}


def evaluation_configs(development, heldout, parent_sha256):
    """Emit all protocols before any candidate training; baselines are explicit."""
    result = {}
    for purpose, suite in (("development", Path(development)), ("heldout", Path(heldout))):
        for section, filename, mode, count in (("primary", "cases.jsonl", "empty", 100),
                                               ("context", "context-cases.jsonl", "context_only", 20),
                                               ("regression", "regression.jsonl", "empty", 100)):
            key = purpose + "-" + section
            result[key] = {"name": suite.name + "-" + section, "cases": str(suite / filename),
                           "purpose": purpose, "system_mode": mode, "seed": 42,
                           "max_new_tokens": 512, "temperature": 0.0, "top_p": 1.0, "expected_cases": count}
        result["v9-baseline-" + purpose + "-primary"] = {
            **result[purpose + "-primary"], "legacy_baseline_adapter_sha256": parent_sha256}
    return result
