"""Execute the authorized pilot diagnostic with official Factory CLI receipts."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from persona_data.loom.diagnostic_evaluation import checkpoint_rank
from persona_data.loom.pilot_diagnostic import verify_bundle
from persona_data.loom.release import verify_release
from persona_data.loom.store import file_hash, read_rows, write_json
from persona_data.models import now

ROOT = Path(__file__).resolve().parents[2]
FACTORY = ROOT.parent / "llama-factory"
ASSETS = ROOT.parent / "llm-training-assets"
WORKSPACE = ROOT / "workspace/loom-pilot-v2-r15"
DATA = ROOT / "data/Isekaijoucho/pilot-v2"
DELIVERY = DATA / "r15-sft-diagnostic-v1"
RELEASE = ROOT / "data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r15"
SUITE = DELIVERY / "development"
CONFIGS = DELIVERY / "experiments"
ARTIFACTS = ASSETS / "artifacts/pilot-r15-diagnostic-v1"
LOOM = ROOT / ".venv/bin/persona-loom"
LF = FACTORY / ".venv-tools/bin/lf-tools"
TEACHER = ROOT / "tool/configs/isekaijoucho-pilot-teacher-r8.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "evaluate", "all"), default="all")
    phase = parser.parse_args().phase
    verify_release(RELEASE)
    DELIVERY.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    state_path = DELIVERY / "progress.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"steps": []}
    if "error" in state:
        state.setdefault("previous_errors", []).append({"error": state.pop("error"), "resumed_at": now()})

    def save(status, pid=None):
        state.update(status=status, recorded_at=now(), controller_pid=os.getpid(), worker_running=pid is not None,
                     worker_pids=[os.getpid(), pid] if pid else [], controller_sha256=file_hash(__file__))
        write_json(state_path, state)
        current = json.loads((DATA / "status.json").read_text())
        current.update(status=status, recorded_at=state["recorded_at"], worker_running=state["worker_running"],
                       worker_pids=state["worker_pids"], controller_pid=os.getpid(), diagnostic_progress=str(state_path),
                       user_style_generated=120, R15_full_120_release_complete=True,
                       machine_judge_calibrated=False, approved_for_expansion=False)
        write_json(DATA / "status.json", current)
        write_json(DATA / "resume-checkpoint.json", current)

    def run(label, args, cwd=ROOT):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = WORKSPACE / "logs" / f"diagnostic-{label}-{stamp}.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "tool/src"), str(FACTORY / "project/src"),
            str(FACTORY / "src"), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
        env.update(WANDB_DISABLED="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        with log.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen(list(map(str, args)), cwd=cwd, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            save(label, child.pid)
            try:
                code = child.wait()
            except BaseException:
                # Helpers persist turn progress and forward termination to their GPU worker.
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
                    try:
                        child.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGTERM)
                        child.wait(timeout=30)
                state["steps"].append({"stage": label, "returncode": child.returncode,
                                       "log": str(log), "interrupted": True, "finished_at": now()})
                raise
        event = {"stage": label, "returncode": code, "log": str(log), "finished_at": now()}
        state["steps"].append(event)
        save(label + "_finished")
        print(json.dumps(event), flush=True)
        if code:
            raise RuntimeError(f"{label} stopped; see {log}")

    def done(path):
        if (path / "manifest.json").exists():
            verify_bundle(path)
            return True
        return False

    def prepare():
        if not done(SUITE):
            run("build-development", [LOOM, "pilot-development", WORKSPACE, RELEASE, SUITE,
                FACTORY / "project/benchmarks/regression.jsonl", TEACHER])
        if not done(CONFIGS):
            run("admit-diagnostic", [LOOM, "pilot-experiments", WORKSPACE, RELEASE, FACTORY,
                ASSETS / "models/Qwen3.5-4B", SUITE, CONFIGS, "--feedback", DATA / "human-calibration-r14-v2"])
        dataset = ARTIFACTS / "dataset"
        if not done(dataset):
            run("import-dataset", [LF, "data", "import", "--config", CONFIGS / "lr5e-5.yaml", "--output", dataset])
        for tag in ("lr5e-5", "lr1e-4"):
            prepared = ARTIFACTS / ("prepared-" + tag)
            if not done(prepared):
                run("prepare-" + tag, [LF, "prepare", "--config", CONFIGS / (tag + ".yaml"),
                    "--dataset", dataset, "--output", prepared])
        for mode in ("short", "full", "general"):
            protocol = ARTIFACTS / ("protocol-" + mode)
            if not done(protocol):
                config = CONFIGS / ("lr5e-5" + ("" if mode == "short" else "-" + mode) + ".yaml")
                run("freeze-development-" + mode, [LF, "benchmark", "freeze", "--config", config,
                    "--dataset", dataset, "--output", protocol])

    def validate_admission_binding():
        verify_bundle(CONFIGS)
        verify_bundle(SUITE)
        admission = json.loads((CONFIGS / "admission.json").read_text())
        expected = {"release_manifest_sha256": file_hash(RELEASE / "manifest.json"),
                    "development_manifest_sha256": file_hash(SUITE / "manifest.json"),
                    "feedback_manifest_sha256": file_hash(DATA / "human-calibration-r14-v2/manifest.json"),
                    "factory_labels_sha256": file_hash(RELEASE / "factory-labels.json"),
                    "diagnostic_training_allowed": True, "approved_for_expansion": False,
                    "new_release_human_review_complete": False}
        if any(admission.get(k) != v for k, v in expected.items()):
            raise ValueError("Diagnostic admission belongs to different data, feedback or development protocol")

    def train():
        for tag in ("lr5e-5", "lr1e-4"):
            prepared, checked = ARTIFACTS / ("prepared-" + tag), ARTIFACTS / ("preflight-" + tag)
            config = CONFIGS / (tag + ".yaml")
            native = yaml.safe_load((prepared / "train.yaml").read_text())
            run_root = Path(native["output_dir"]).parent
            if not done(checked):
                if checked.exists():
                    raise ValueError("Previous preflight is incomplete/failed; preserve it and diagnose before retry")
                run("preflight-" + tag, [LF, "preflight", "--config", config, "--prepared", prepared, "--output", checked])
            if not done(run_root):
                override = []
                if not run_root.exists():
                    run("start-" + tag, [LF, "receipt", "start", "--prepared", prepared, "--preflight", checked])
                else:
                    checkpoints = sorted((run_root / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
                    if not checkpoints:
                        raise ValueError("Interrupted training has no resumable checkpoint; preserve this run")
                    last = checkpoints[-1]
                    run("check-resume-" + tag, [LF, "receipt", "check-resume", "--run", run_root, "--checkpoint", last])
                    verify_checkpoint(run_root, last, tag)
                    override = ["resume_from_checkpoint=" + str(last)]
                run("train-" + tag, ["flock", ASSETS / "artifacts/gpu.lock", FACTORY / ".venv/bin/llamafactory-cli",
                    "train", prepared / "train.yaml", *override], cwd=FACTORY)
                trainer = json.loads((run_root / "adapter/trainer_state.json").read_text())
                if trainer.get("epoch", 0) < 1.999 or trainer["global_step"] < 1:
                    raise ValueError("Native training did not finish the configured two epochs")
                checkpoints = sorted((run_root / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
                if len(checkpoints) != 2:
                    raise ValueError("Both epoch checkpoints must be retained")
                inspections = [verify_checkpoint(run_root, checkpoint, tag) for checkpoint in checkpoints]
                if inspections[0]["files"]["adapter_model.safetensors"] == inspections[1]["files"]["adapter_model.safetensors"]:
                    raise ValueError("Second epoch did not change adapter weights")
                run("finish-" + tag, [LF, "receipt", "finish", "--run", run_root])
            if not done(ARTIFACTS / ("reload-" + tag)):
                run("reload-" + tag, [LF, "verify-load", "--config", config,
                    "--adapter", run_root / "adapter", "--output", ARTIFACTS / ("reload-" + tag)])

    def verify_checkpoint(run_root, checkpoint, tag):
        output = ARTIFACTS / "checkpoint-checks" / (tag + "-" + checkpoint.name + ".json")
        run("inspect-" + tag + "-" + checkpoint.name, [FACTORY / ".venv/bin/python",
            ROOT / "tool/scripts/verify_pilot_checkpoint.py", "--run", run_root, "--checkpoint", checkpoint,
            "--output", output], cwd=FACTORY)
        return json.loads(output.read_text())

    def evaluate():
        current = json.loads((FACTORY / "project/state/current-model.json").read_text())
        baseline = ROOT.parent / current["adapter_path"]
        state["initial_current_model_sha256"] = file_hash(FACTORY / "project/state/current-model.json")
        candidates = [{"version": "base", "adapter": None}, {"version": "v9", "adapter": str(baseline)}]
        for tag, lr in (("lr5e-5", 5e-5), ("lr1e-4", 1e-4)):
            native = yaml.safe_load((CONFIGS / (tag + ".native.yaml")).read_text())
            adapter = Path(native["output_dir"])
            checkpoints = sorted(adapter.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if len(checkpoints) != 2:
                raise ValueError("Expected an epoch-one and epoch-two checkpoint for each learning rate")
            for checkpoint in checkpoints:
                trainer = json.loads((checkpoint / "trainer_state.json").read_text())
                losses = [r["eval_loss"] for r in trainer["log_history"] if "eval_loss" in r]
                if not losses or not math.isfinite(losses[-1]):
                    raise ValueError("Checkpoint has no finite validation loss")
                candidates.append({"version": tag + "-epoch" + str(round(trainer["epoch"])),
                    "adapter": str(checkpoint), "learning_rate": lr, "epoch": trainer["epoch"],
                    "validation_loss": losses[-1]})
        for candidate in candidates:
            version, adapter = candidate["version"], candidate["adapter"]
            for mode in ("short", "general"):
                output = ARTIFACTS / "evaluations" / (version + "-" + mode)
                if not done(output):
                    config = CONFIGS / ("lr5e-5" + ("" if mode == "short" else "-general") + ".yaml")
                    args = [LF, "eval", "--config", config, "--protocol", ARTIFACTS / ("protocol-" + mode),
                            "--output", output]
                    if adapter:
                        args += ["--adapter", adapter]
                    if output.exists():
                        args += ["--resume"]
                    run("evaluate-" + version + "-" + mode, args)
                candidate[mode + "_run"] = str(output)
            scored = DELIVERY / "scores" / version
            if not done(scored):
                run("score-" + version, [LOOM, "score-pilot", WORKSPACE, RELEASE, SUITE,
                    candidate["short_run"], scored, version, TEACHER])
            candidate["metrics"] = json.loads((scored / "report.json").read_text())["metrics"]
            # Exact short-answer regression is deliberately separate from role rules.
            from sys import path as python_path
            if str(FACTORY / "project/src") not in python_path:
                python_path.insert(0, str(FACTORY / "project/src"))
            from lf_tools.regression import score_regression
            actual = read_rows(Path(candidate["general_run"]) / "responses.jsonl")
            candidate["general_regression"] = score_regression([r["text"] for r in actual], read_rows(SUITE / "general.jsonl"))
            write_json(DELIVERY / "comparison-progress.json", {"candidates": candidates})
        selected = min(candidates[2:], key=checkpoint_rank)
        full = ARTIFACTS / "evaluations" / (selected["version"] + "-full")
        if not done(full):
            args = [LF, "eval", "--config", CONFIGS / "lr5e-5-full.yaml", "--protocol", ARTIFACTS / "protocol-full",
                    "--output", full, "--adapter", selected["adapter"]]
            if full.exists():
                args += ["--resume"]
            run("evaluate-selected-full", args)
        full_scores = DELIVERY / "scores" / (selected["version"] + "-full")
        if not done(full_scores):
            run("score-selected-full", [LOOM, "score-pilot", WORKSPACE, RELEASE, SUITE, full, full_scores,
                selected["version"] + "-full", TEACHER])
        human = DELIVERY / "human-review"
        if not done(human):
            run("prepare-human-review", [LOOM, "pilot-model-review", SUITE, selected["short_run"], candidates[1]["short_run"], human])
        chat = {"model_name_or_path": str(ASSETS / "models/Qwen3.5-4B"), "adapter_name_or_path": selected["adapter"],
                "template": "qwen3_5", "enable_thinking": False, "infer_backend": "huggingface", "infer_dtype": "bfloat16"}
        (DELIVERY / "selected-chat.yaml").write_text(yaml.safe_dump(chat, allow_unicode=True, sort_keys=False))
        if state["initial_current_model_sha256"] != file_hash(FACTORY / "project/state/current-model.json"):
            raise ValueError("Current model pointer changed during diagnosis")
        report = {"status": "diagnostic_complete_awaiting_human_review", "recorded_at": now(),
            "release_manifest_sha256": file_hash(RELEASE / "manifest.json"),
            "experiments_manifest_sha256": file_hash(CONFIGS / "manifest.json"),
            "development_manifest_sha256": file_hash(SUITE / "manifest.json"),
            "candidates": candidates, "recommended_diagnostic_candidate": selected,
            "selected_full_prompt_metrics": json.loads((full_scores / "report.json").read_text())["metrics"],
            "selection_order": ["critical_turns", "descending_joint_rule_and_responsive_rate", "repetition_rate",
                                "validation_loss", "learning_rate", "epoch"],
            "frozen_evaluation_consumed": False, "formal_expansion_approved": False, "model_accepted": False,
            "human_review": str(human), "current_model": "v9", "weights_location": str(ASSETS / "artifacts/runs")}
        write_json(DELIVERY / "report.json", report)
        from persona_data.loom.pilot_report import archive_receipts, write_summary
        archive_receipts(DELIVERY, ARTIFACTS, sorted({Path(c["adapter"]).parent.parent for c in candidates[2:]}))
        write_summary(DELIVERY, RELEASE)

    try:
        save("pilot_diagnostic_started")
        if phase in {"prepare", "all"}:
            prepare()
        validate_admission_binding()
        if phase in {"train", "all"}:
            train()
        if phase in {"evaluate", "all"}:
            evaluate()
        save("pilot_diagnostic_" + phase + "_complete")
    except BaseException as exc:
        state["error"] = type(exc).__name__ + ": " + str(exc)
        save("pilot_diagnostic_stopped_saved")
        raise


if __name__ == "__main__":
    main()
