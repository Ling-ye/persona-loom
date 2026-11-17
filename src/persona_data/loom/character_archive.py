"""Allowlisted, independently verifiable private training and audit archives."""
import json
import shutil
import zipfile
from pathlib import Path

import yaml

from ..models import digest
from .character_authorization import verify_calibration_receipt, verify_production_admission
from .character_production import check_production_records
from .pilot_diagnostic import artifact_stage, verify_bundle
from .release import verify_release
from .store import file_hash, read_rows, write_json, write_rows


def seal_directory(root, kind, **binding):
    files = {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()}
    write_json(root / "manifest.json", {"kind": kind, **binding, "files": files})


def archive_character(store, recipe, release, experiments, production, output, calibration_id):
    release, experiments, production, output = map(Path, (release, experiments, production, output))
    manifest = verify_release(release)
    verify_bundle(experiments)
    verify_bundle(production / "snapshot")
    if not manifest.complete or manifest.counts != recipe.targets:
        raise ValueError("Archive requires a complete sealed release")
    calibration = store.get("calibration", calibration_id)
    verify_calibration_receipt(store, recipe, calibration)
    if calibration["binding"]["release_manifest_sha256"] != file_hash(release / "manifest.json"):
        raise ValueError("Archive calibration differs from release")
    records = read_rows(release / "dialogues.jsonl")
    verify_production_admission(store, recipe, records)
    stats = check_production_records(store, recipe, records, complete=True)
    release_hash = file_hash(release / "manifest.json")
    with artifact_stage(output) as stage:
        training, audit = stage / "training", stage / "audit"
        training.mkdir()
        audit.mkdir()
        # Native metadata is preserved for audited import; portable copies contain messages only.
        rows = read_rows(release / "records.jsonl")
        write_rows(training / "records.jsonl", rows)
        for split in recipe.targets:
            write_rows(training / (split + ".jsonl"), [r for r in rows if r["split"] == split])
            chosen = [r for r in records if r["plan"]["split"] == split]
            write_rows(training / (split + ".messages.jsonl"), [{"messages": r["messages"]} for r in chosen])
        write_rows(training / "index.jsonl", [{"id": r["id"], "sha256": digest(r),
            "split": r["plan"]["split"], "category": r["plan"]["category"],
            "scene_mode": r["plan"]["scene_mode"], "turns": r["plan"]["turns"],
            "synthesized_dialogue": True} for r in records])
        write_json(training / "statistics.json", stats)
        write_json(training / "release-reference.json", {"manifest_sha256": release_hash})
        shutil.copytree(experiments, training / "local-training-configs")
        # Separate relocatable data input; native configs remain pinned to the local model/runtime.
        data = yaml.safe_load((experiments / "data.yaml").read_text(encoding="utf-8"))
        data["sources"] = [{"path": "records.jsonl", "format": "persona_records", "kind": "synthetic",
                            "provenance": "release-reference.json"}]
        (training / "portable-data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        (training / "README.txt").write_text(
            f"Private synthetic Amiya data, end of episode 8. {recipe.targets['train']} train / "
            f"{recipe.targets['validation']} validation logical dialogues.\n"
            "All assistant turns supervised. No student system, role card or evidence IDs.\n"
            "Each complete assistant reply contains 博士; explicit strangers are not addressed as Doctor.\n"
            "Synthetic actions and dialogue are not canonical source facts. Data approval is delegated agent review.\n"
            "No formal SFT or model persona verification has been performed.\n"
            "Use portable-data.yaml in an lf-tools experiment with your local runtime, base and native configs.\n"
            "Keep original native configs for local reproduction. Do not reuse any GPU preflight adapter.\n",
            encoding="utf-8")
        seal_directory(training, "character_training_archive_v1", recipe_sha256=digest(recipe.model_dump()),
                       release_manifest_sha256=release_hash)
        # Explicit object kinds, no runtime database, tokenized caches, credentials or model weights.
        for kind in ("character", "character_preparation", "persona", "behavior", "evidence", "interaction",
                     "recipe", "run_binding", "plan", "plan_fit", "plan_rejection", "plan_provenance",
                     "generated", "reviewed", "turn_review", "attempt_outcome", "suffix_repair",
                     "dialogue_checkpoint", "early_termination", "actor_style", "character_delivery", "review_provenance",
                     "review_protocol_failure", "character_blind_review", "calibration_history_coverage", "calibration_blind_verification",
                     "character_fact_review",
                     "teacher_call", "technical_failure", "planning_technical_failure", "character_authorization",
                     "character_sample_review", "character_data_review", "calibration", "agent_review",
                     "build_event", "production_checkpoint", "accepted", "unified_review", "evidence_gap",
                     "efficiency_gate", "efficiency_regression_gate", "production_queue",
                     "transport_attempt", "request_failure", "request_completed"):
            write_rows(audit / (kind + ".jsonl"), store.objects(kind))
        config = store.get("character_preparation", recipe.character_id)
        for source in config["sources"]:
            receipt_path = store.root / "sources" / (source["id"] + ".json")
            if not receipt_path.exists():
                continue
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            for name in (receipt_path.name, receipt["raw_file"], receipt["text_file"]):
                path = store.root / "sources" / name
                if path.parent != store.root / "sources":
                    raise ValueError("Source archive path escaped source directory")
                dest = audit / "sources" / name
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, dest)
        for name in ("snapshot", "pilot", "calibration", "evaluation", "generation-origin", "reuse-evidence"):
            if (production / name).exists():
                shutil.copytree(production / name, audit / name)
        for name in ("coverage.json", "source-splits.json", "voice-dossier.json", "efficiency-usage.json"):
            if (store.root / name).exists():
                shutil.copyfile(store.root / name, audit / name)
        write_json(audit / "calibration-receipt.json", calibration)
        seal_directory(audit, "character_audit_archive_v1", release_manifest_sha256=release_hash,
                       training_manifest_sha256=file_hash(training / "manifest.json"))
        for name in ("training", "audit"):
            root = stage / name
            verify_bundle(root)
            with zipfile.ZipFile(stage / (name + ".zip"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(root).as_posix())
            # Verify the archive bytes independently against every sealed file.
            with zipfile.ZipFile(stage / (name + ".zip")) as archive:
                for rel, expected in json.loads((root / "manifest.json").read_text())["files"].items():
                    if digest(archive.read(rel)) != expected:
                        raise ValueError("Archive content hash mismatch: " + rel)
        seal_directory(stage, "character_private_archives_v1", release_manifest_sha256=release_hash,
                       training_manifest_sha256=file_hash(training / "manifest.json"),
                       audit_manifest_sha256=file_hash(audit / "manifest.json"))
    return {"output": str(output.resolve()), "status": "candidate_data_archived", "model_validated": False}
