"""Emit native LLaMA-Factory experiments; training remains owned by that project."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml

from ..models import digest
from .contracts import DialogueRecord, Recipe
from .release import supervision_statistics, verify_release
from .store import factory_digest, file_hash, read_rows, write_json, write_rows


def native_recipe(model, output, learning_rate=5e-5, parent=None, *, stage="sft"):
    if stage not in {"sft", "dpo"} or (stage == "dpo" and not parent):
        raise ValueError("Training stage must be explicit; DPO requires a parent adapter")
    result = {
        "model_name_or_path": str(Path(model).resolve()), "stage": stage, "do_train": True,
        "finetuning_type": "lora", "lora_target": "all", "lora_rank": 16, "lora_alpha": 32, "lora_dropout": .05,
        "quantization_bit": 4, "quantization_method": "bnb", "bf16": True,
        "freeze_vision_tower": True, "freeze_multi_modal_projector": True,
        "template": "qwen3_5", "enable_thinking": False, "cutoff_len": 4096,
        "train_on_prompt": False, "mask_history": False, "packing": False,
        "flash_attn": "sdpa", "gradient_checkpointing": True,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": 16,
        "learning_rate": learning_rate, "num_train_epochs": 1 if stage == "dpo" else 2,
        "lr_scheduler_type": "cosine", "warmup_ratio": .05, "optim": "adamw_torch",
        "seed": 42, "data_seed": 42, "logging_steps": 1, "logging_nan_inf_filter": False,
        "save_strategy": "epoch", "save_total_limit": 2, "eval_strategy": "epoch",
        "eval_dataset": "validation", "do_eval": True,
        "dataloader_num_workers": 0, "preprocessing_num_workers": 1, "report_to": "none",
        "output_dir": str(Path(output).resolve() / "adapter"),
    }
    if parent:
        result.update(adapter_name_or_path=str(Path(parent).resolve()), create_new_adapter=False)
    if stage == "dpo":
        result.update(ref_model=str(Path(model).resolve()),
                      ref_model_adapters=str(Path(parent).resolve()), ref_model_quantization_bit=4,
                      create_new_adapter=False, pref_beta=.1, pref_loss="sigmoid")
    return result


def approved_calibration(store, recipe=None, behavior_id=None):
    records = [r for r in store.objects("calibration") if r["approved_for_expansion"]]
    if recipe:
        records = [r for r in records if r["binding"]["recipe_sha256"] == digest(recipe.model_dump())]
    if behavior_id:
        records = [r for r in records if r["binding"].get("behavior_id") == behavior_id]
    return records[-1] if records else None


def write_experiments(store, release, factory_root, model, suite, output, calibration_id):
    release, output, factory_root = Path(release).resolve(), Path(output).resolve(), Path(factory_root).resolve()
    manifest = verify_release(release)
    calibration = store.get("calibration", calibration_id)
    if not manifest.complete or not calibration["approved_for_expansion"]:
        raise ValueError("Complete pilot and imported human calibration approval are required")
    if calibration["binding"].get("behavior_sha256") != manifest.behavior_sha256:
        raise ValueError("Calibration belongs to a different BehaviorPack")
    recipe = Recipe.model_validate_json((release / "recipe.json").read_text(encoding="utf-8"))
    supervision = supervision_statistics([
        DialogueRecord.model_validate(r) for r in read_rows(release / "dialogues.jsonl")])
    if sum(v for k, v in recipe.turn_mixture.items() if k != "1") > 0:
        for split in recipe.targets:
            if not supervision["by_split"].get(split, {}).get("supervised_continuations", 0):
                raise ValueError(f"Multi-turn SFT requires supervised continuations in {split}; "
                                 "check accepted dialogues, segmentation and target masks")
    if output.exists():
        raise ValueError("Experiment configurations are immutable")
    output.mkdir(parents=True)
    runtime = {"factory_root": str(factory_root), "training_python": str(factory_root / ".venv/bin/python"),
               "gpu_lock": str(factory_root.parent / "llm-training-assets/artifacts/gpu.lock"),
               "tracking": "none"}
    data = {"name": manifest.id, "stage": "sft", "sources": [
        {"path": str(release / "records.jsonl"), "format": "persona_records", "kind": "synthetic",
         "provenance": str(release / "manifest.json")}],
        "seed": 42, "targets": dict(Counter(r["split"] for r in read_rows(release / "records.jsonl")))}
    evaluation = {"name": "loom-v1-frozen-short", "cases": str(Path(suite).resolve() / "cases.jsonl"),
                  "purpose": "development", "system_mode": "short", "seed": 42, "max_new_tokens": 512,
                  "temperature": 0.0, "top_p": 1.0, "expected_cases": 200}
    from .context import IDENTITY
    character = {"id": "isekaijoucho", "identity": "ヰ世界情緒", "language": "zh",
                 "short_prompt": IDENTITY, "full_prompt": IDENTITY, "rules": []}
    def save(name, obj):
        (output / name).write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
    save("runtime.yaml", runtime)
    save("data.yaml", data)
    save("evaluation.yaml", evaluation)
    save("character.yaml", character)
    for tag, lr in (("lr5e-5", 5e-5), ("lr1e-4", 1e-4)):
        run = factory_root.parent / "llm-training-assets/artifacts/runs" / (manifest.id + "-" + tag)
        save(tag + ".native.yaml", native_recipe(model, run, lr))
        save(tag + ".yaml", {"name": manifest.id + "-" + tag, "workspace": str(run.parent.parent),
                            "runtime": "runtime.yaml", "data": "data.yaml", "training": tag + ".native.yaml",
                            "evaluation": "evaluation.yaml", "character": "character.yaml"})
    write_json(output / "binding.json", {"release_manifest_sha256": file_hash(release / "manifest.json"),
               "calibration_id": calibration_id, "calibration_sha256": digest(calibration),
               "suite_manifest_sha256": file_hash(Path(suite) / "manifest.json"),
               "multi_turn_supervision": supervision,
               "fresh_adapter": True, "status": "awaiting_factory_import_label_audit_and_gpu_preflight"})
    return {"output": str(output), "experiments": ["lr5e-5.yaml", "lr1e-4.yaml"],
            "status": "prepared_configs_only"}


def audit_factory(release, model, output, factory_python):
    from ..factory_supervision import prepare
    verify_release(release)
    return prepare(Path(release) / "records.jsonl", Path(model), Path(output), cutoff_len=4096,
                   template_name="qwen3_5", factory_python=str(factory_python))


def preference_release(store, pairs_path, response_paths, parent_sha256, output):
    """Only actual candidates from the selected SFT may enter preference training."""
    responses = {}
    for path in response_paths:
        for row in read_rows(path):
            if row.get("parent_adapter_sha256") != parent_sha256:
                raise ValueError("Actual response binding differs from selected SFT")
            key = row["response_id"]
            if key in responses:
                raise ValueError("Duplicate actual-model response ID")
            source = Path(row["source_run"])
            source_binding = json.loads((source / "binding.json").read_text(encoding="utf-8"))
            if (factory_digest(source_binding) != row["binding_sha256"] or
                    source_binding["adapter"]["sha256"] != parent_sha256):
                raise ValueError("Actual candidate source binding changed")
            originals = [r for r in read_rows(source / "responses.jsonl")
                         if r["row_sha256"] == row["source_row_sha256"]]
            if len(originals) != 1:
                raise ValueError("Candidate missing from actual model run")
            original = originals[0]
            if factory_digest({k: v for k, v in original.items() if k != "row_sha256"}) != original["row_sha256"]:
                raise ValueError("Original actual response was modified")
            prompt = list(original["messages"])
            system = original.get("agent_system", original.get("system", ""))
            if system:
                prompt = [{"role": "system", "content": system}, *prompt]
            if prompt != row["prompt"] or original["text"] != row["text"]:
                raise ValueError("Candidate differs from the actual output")
            responses[key] = row
    pairs = read_rows(pairs_path)
    accepted, group_splits, seen = [], {}, set()
    for pair in pairs:
        if pair["id"] in seen:
            raise ValueError("Duplicate preference pair")
        seen.add(pair["id"])
        a, b = (responses[pair[k]] for k in ("chosen_response_id", "rejected_response_id"))
        if a["prompt"] != b["prompt"] or a["text"] == b["text"]:
            raise ValueError("DPO candidates require identical prompts and different actual outputs")
        if not pair.get("decisive") or not pair.get("reason") or pair["split"] not in {"train", "validation"}:
            raise ValueError("Preference is undecidable or missing review")
        if not pair.get("chosen_compliant") or not pair.get("rejected_compliant"):
            raise ValueError("Persona DPO requires both candidates to satisfy customization")
        if max(len(a["text"]), len(b["text"])) / max(1, min(len(a["text"]), len(b["text"]))) > 2:
            raise ValueError("Preference length ratio exceeds 2")
        if not pair["group_ids"]:
            raise ValueError("Preference group provenance is required")
        keys = set(pair["group_ids"]) | {"prompt:" + digest(a["prompt"]), "case:" + a["case_id"], "case:" + b["case_id"]}
        for key in keys:
            if group_splits.setdefault(key, pair["split"]) != pair["split"]:
                raise ValueError("Preference source/scenario crosses splits")
        accepted.append({"pair_id": pair["id"], "split": pair["split"], "prompt": a["prompt"],
                         "chosen": a["text"], "rejected": b["text"], "group_id": pair["group_ids"][0],
                         "group_ids": pair["group_ids"], "parent_adapter_sha256": parent_sha256,
                         "prompt_sha256": factory_digest(a["prompt"]),
                         "review": {"accepted": True, "reason": pair["reason"]},
                         "failure_case_ids": sorted(set(pair.get("failure_case_ids", [])) | {a["case_id"], b["case_id"]}),
                         "response_ids": [pair["chosen_response_id"], pair["rejected_response_id"]],
                         "human_reviewed": pair.get("human_reviewed", False)})
    counts = Counter(p["split"] for p in accepted)
    if counts["train"] < 300 or counts["validation"] < 60:
        raise ValueError(f"DPO requires at least 300 train / 60 validation pairs; got {dict(counts)}")
    output = Path(output)
    if output.exists():
        raise ValueError("Preference release is immutable")
    output.mkdir(parents=True)
    write_rows(output / "records.jsonl", accepted)
    manifest = {"stage": "dpo", "counts": dict(counts), "parent_adapter_sha256": parent_sha256,
                "inputs": {str(p): file_hash(p) for p in [pairs_path, *response_paths]},
                "records_sha256": file_hash(output / "records.jsonl"), "beta": .1, "learning_rate": 5e-6, "epochs": 1}
    write_json(output / "manifest.json", manifest)
    for pair in accepted:
        for case in pair["failure_case_ids"]:
            store.consume_evaluation(case, "preference_training:" + pair["pair_id"])
    return manifest


def export_candidates(run, output):
    """Convert a sealed Factory evaluation into parent-bound actual candidates."""
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "evaluation" or factory_digest(manifest["files"]) != manifest["content_sha256"]:
        raise ValueError("Expected a sealed Factory evaluation")
    for name, expected in manifest["files"].items():
        target = (run / name).resolve()
        if not target.is_relative_to(run.resolve()) or file_hash(target) != expected:
            raise ValueError("Evaluation artifact changed")
    binding = json.loads((run / "binding.json").read_text(encoding="utf-8"))
    if not binding.get("adapter"):
        raise ValueError("Preference candidates require the selected SFT adapter")
    exported = []
    for row in read_rows(run / "responses.jsonl"):
        if row["row_sha256"] != factory_digest({k: v for k, v in row.items() if k != "row_sha256"}):
            raise ValueError("Modified actual response")
        prompt = list(row["messages"])
        system = row.get("agent_system", row.get("system", ""))
        if system:
            prompt = [{"role": "system", "content": system}, *prompt]
        exported.append({"response_id": factory_digest([binding, row["row_sha256"]]),
                         "prompt": prompt, "text": row["text"], "case_id": row["case_id"],
                         "parent_adapter_sha256": binding["adapter"]["sha256"],
                         "source_run": str(run.resolve()), "source_row_sha256": row["row_sha256"],
                         "binding_sha256": factory_digest(binding)})
    if Path(output).exists():
        raise ValueError("Candidate export already exists")
    write_rows(output, exported)
    return {"candidates": len(exported), "output": str(output)}


def write_dpo_experiment(preferences, parent, model, factory_root, suite, output):
    preferences, parent, output = Path(preferences).resolve(), Path(parent).resolve(), Path(output).resolve()
    factory_root = Path(factory_root).resolve()
    manifest = json.loads((preferences / "manifest.json").read_text(encoding="utf-8"))
    if file_hash(preferences / "records.jsonl") != manifest["records_sha256"]:
        raise ValueError("Preference release changed")
    if manifest["counts"].get("train", 0) < 300 or manifest["counts"].get("validation", 0) < 60:
        raise ValueError("Insufficient DPO pairs")
    if output.exists():
        raise ValueError("DPO experiment is immutable")
    output.mkdir(parents=True)
    def save(name, obj):
        (output / name).write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
    save("runtime.yaml", {"factory_root": str(factory_root), "training_python": str(factory_root / ".venv/bin/python"),
                          "gpu_lock": str(factory_root.parent / "llm-training-assets/artifacts/gpu.lock"),
                          "tracking": "none"})
    save("data.yaml", {"name": preferences.name, "stage": "dpo", "parent_adapter": str(parent),
                      "sources": [{"path": str(preferences / "records.jsonl"), "format": "preferences",
                                   "kind": "synthetic"}], "targets": manifest["counts"], "seed": 42})
    save("native.yaml", native_recipe(model, factory_root.parent / "llm-training-assets/artifacts/runs" /
                                     (preferences.name + "-dpo"), 5e-6, parent, stage="dpo"))
    from .context import IDENTITY
    save("character.yaml", {"id": "isekaijoucho", "identity": "ヰ世界情緒",
                            "short_prompt": IDENTITY, "full_prompt": IDENTITY})
    save("evaluation.yaml", {"name": "loom-dpo-comparison", "cases": str(Path(suite).resolve() / "cases.jsonl"),
                             "purpose": "development", "system_mode": "short", "seed": 42,
                             "max_new_tokens": 512, "temperature": 0.0, "top_p": 1.0, "expected_cases": 200})
    save("experiment.yaml", {"name": preferences.name + "-dpo",
                             "workspace": str(factory_root.parent / "llm-training-assets/artifacts"),
                             "runtime": "runtime.yaml", "data": "data.yaml", "training": "native.yaml",
                             "evaluation": "evaluation.yaml", "character": "character.yaml"})
    write_json(output / "binding.json", {"parent_sha256": manifest["parent_adapter_sha256"],
               "preference_manifest_sha256": file_hash(preferences / "manifest.json"),
               "status": "awaiting_factory_parent_hash_check_label_audit_and_memory_preflight"})
    return {"output": str(output), "status": "prepared_configs_only"}
