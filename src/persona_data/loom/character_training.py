"""Separate clean-base adapters and auditable A/B/C experiment definitions."""
from pathlib import Path
import os

import yaml

from ..models import digest
from .character import character_for, full_role_card
from .character_evaluation import evaluation_configs
from .contracts import DialogueRecord
from .identity_evaluation import verify_suite
from .identity_training import V9_TARGETS
from .pilot_diagnostic import artifact_stage
from .release import supervision_statistics, verify_release
from .store import file_hash, read_rows, write_json
from .training import native_recipe


def write_experiments(store, recipe, factory_root, model, output, *, release=None, calibration_id=None):
    character = character_for(store, recipe=recipe)
    if character is None or recipe.targets not in ({"train": 300, "validation": 60}, {"train": 100, "validation": 20}):
        raise ValueError("Character SFT requires an explicitly supported character recipe")
    factory_root, model, output = map(lambda p: Path(p).resolve(), (factory_root, model, output))
    heldout = Path(recipe.pilot.reserved_suite).resolve()
    definition = verify_suite(heldout)
    development = Path(definition["counterpart"])
    other = verify_suite(development)
    if (definition["purpose"] != "heldout" or other["purpose"] != "development"
            or definition["counterpart_sha256"] != file_hash(development / "manifest.json")
            or any(s["character_binding"]["character_sha256"] != character.fingerprint for s in (definition, other))):
        raise ValueError("Character evaluation binding differs")
    manifest, calibration, supervision = None, None, None
    if release:
        release = Path(release).resolve()
        manifest = verify_release(release)
        if (not manifest.complete or manifest.recipe_sha256 != digest(recipe.model_dump(mode="json"))
                or manifest.counts != recipe.targets):
            raise ValueError("Training requires this complete release with the configured counts")
        if not calibration_id:
            raise ValueError("Import bound data calibration for this release before exporting trainable configs")
        calibration = store.get("calibration", calibration_id)
        from .character_authorization import verify_calibration_receipt
        verify_calibration_receipt(store, recipe, calibration)
        if (not calibration["approved_for_expansion"]
                or calibration["binding"].get("release_manifest_sha256") != file_hash(release / "manifest.json")
                or calibration["binding"].get("behavior_sha256") != manifest.behavior_sha256
                or calibration["binding"].get("recipe_sha256") != digest(recipe.model_dump(mode="json"))):
            raise ValueError("Data calibration must bind this exact release, recipe and behavior")
        records = [DialogueRecord.model_validate(r) for r in read_rows(release / "dialogues.jsonl")]
        if recipe.production:
            from .character_authorization import verify_production_admission
            verify_production_admission(store, recipe, [r.model_dump(mode="json") for r in records])
        if any(r.plan.character_id != character.id or any(m.role == "system" for m in r.messages) for r in records):
            raise ValueError("Character training must contain only user/assistant input")
        if any(r.supervised_assistant_indices != list(range(r.plan.turns)) for r in records):
            raise ValueError("Character v1 supervises every accepted assistant turn")
        supervision = supervision_statistics(records)
    assets = Path(os.environ.get("LLM_TRAINING_ASSETS", factory_root.parent / "llm-training-assets")).resolve()
    runs = assets / "artifacts/runs" / recipe.id
    native = native_recipe(model, runs, stage="sft")
    native.update(lora_target=",".join(sorted(V9_TARGETS)), default_system="", do_train=bool(release))
    if any(key in native for key in ("adapter_name_or_path", "resume_from_checkpoint", "ref_model")):
        raise ValueError("A character always starts a fresh adapter from the clean base")
    documents = {"sft.native.yaml": native,
        "runtime.yaml": {"factory_root": str(factory_root), "training_python": str(factory_root / ".venv/bin/python"),
                         "gpu_lock": str(assets / "artifacts/gpu.lock"), "tracking": "none"},
        "data.yaml": {"name": recipe.id, "stage": "sft", "input_policy": "no_identity_v1",
                      "seed": recipe.seed, "sources": [{"path": str(release / "records.jsonl"),
                      "format": "persona_records", "kind": "synthetic",
                      "provenance": str(release / "manifest.json")}] if release else [],
                      "targets": recipe.targets},
        "character.yaml": {"id": character.character_id, "identity": character.name, "language": character.language,
                           "world": character.world, "timeline": character.canon_cutoff,
                           "short_prompt": f"你是{character.name}。", "full_prompt": full_role_card(store, character),
                           "rules": [], "mask_patterns": [character.name, *character.aliases, character.default_interlocutor]},
    }
    evaluations = evaluation_configs(development, heldout)
    for name, evaluation in evaluations.items():
        documents[name + ".evaluation.yaml"] = evaluation
        documents[name + ".yaml"] = {
            "name": recipe.id + "-" + name, "workspace": str(runs.parent.parent),
            "runtime": "runtime.yaml", "data": "data.yaml", "training": "sft.native.yaml",
            "evaluation": name + ".evaluation.yaml", "character": "character.yaml"}
    documents["sft.yaml"] = {**documents["C-development-primary.yaml"], "name": recipe.id + "-sft"}
    with artifact_stage(output) as stage:
        for name, value in documents.items():
            (stage / name).write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
        binding = {"kind": "character_experiments_v1", "character_sha256": character.fingerprint,
                   "recipe_sha256": digest(recipe.model_dump(mode="json")), "fresh_adapter": True,
                   "base_path": str(model), "release_manifest_sha256": file_hash(release / "manifest.json") if release else None,
                   "calibration_sha256": digest(calibration) if calibration else None,
                   "development_sha256": file_hash(development / "manifest.json"),
                   "heldout_sha256": file_hash(heldout / "manifest.json"), "multi_turn_supervision": supervision,
                   "training_enabled": bool(release), "status": "requires_factory_labels_and_gpu_preflight" if release
                   else "preview_only_waiting_for_reviewed_dataset"}
        write_json(stage / "binding.json", binding)
        # These commands intentionally never launch training while preparing the artifact.
        instructions = (
            "A: clean base, no --adapter, empty system.\n"
            "B: the same clean base, no --adapter, full character card.\n"
            "C: the same base, pass --adapter <new-character-adapter>, empty system.\n"
            "Freeze each *.evaluation.yaml via its matching experiment YAML before lf-tools eval.\n"
            "Use development cases for model selection; heldout only after selecting a checkpoint.\n"
            "Trainable exports require authorized data calibration of the exact release. Agent review is not human model evaluation.\n"
            "Run lf-tools data import, prepare and\n"
            "preflight (actual tokenizer labels and longest-sequence optimizer step) before official LLaMA-Factory train.\n"
            "Do not continue another character adapter. A/B must bind adapter=null, C must bind this training run.\n"
        )
        (stage / "RUN.txt").write_text(instructions, encoding="utf-8")
        write_json(stage / "manifest.json", {"kind": "character_experiments_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(output), "status": binding["status"], "training_enabled": bool(release)}
