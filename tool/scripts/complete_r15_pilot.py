"""Resume the authorized R15 pilot through audited milestones and publication."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from persona_data.loom.cli import recipe_at
from persona_data.loom.pilot import progress, quota_slots
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, write_json
from persona_data.models import digest, now

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace/loom-pilot-v2-r15"
RECIPE = ROOT / "tool/configs/loom-pilot-v2-r15.yaml"
TEACHER = ROOT / "tool/configs/isekaijoucho-pilot-teacher-r8.yaml"
FACTORY = ROOT.parent / "llama-factory/.venv/bin/python"
MODEL = ROOT.parent / "llm-training-assets/models/Qwen3.5-4B"
DATA = ROOT / "data/Isekaijoucho/pilot-v2"
OUTPUT = DATA / "r15-completion-v1"
RELEASE = ROOT / "data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r15"
PERSONA = "isekaijoucho-pilot-v2-d70a058c897b"
EXPECTED_RUN = "b645161bec6786ba51834b26696c10ef2cd5404aff0f53ec4f8a220ee8cb4895"


def snapshot():
    with Store(WORKSPACE, read_only=True) as store:
        return progress(store, recipe_at(RECIPE), persist=False)


def main():
    os.chdir(ROOT)
    OUTPUT.mkdir(exist_ok=True)
    state_path = OUTPUT / "progress.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"stages": []}
    recipe = recipe_at(RECIPE)
    with Store(WORKSPACE, read_only=True) as store:
        binding = store.get("run_binding", recipe.id)
        if binding["id"] != EXPECTED_RUN or binding["recipe"] != recipe.model_dump(mode="json"):
            raise ValueError("R15 recipe/run binding changed")
        engine_root = ROOT / "tool/src/persona_data/loom"
        for name, expected in binding["engine"].items():
            if file_hash(engine_root / name) != expected:
                raise ValueError("R15 generation engine changed: " + name)
        first = {s["id"] for s in quota_slots(recipe)[:12]}
        preserved = {r["plan"]["id"]: digest(r) for r in store.objects("accepted") if r["plan"]["id"] in first}
        if len(preserved) != 12:
            raise ValueError("The verified first 12 R15 dialogues are missing")
    receipt = OUTPUT / "execution-scope.json"
    if not receipt.exists():
        write_json(receipt, {"recorded_at": now(), "source": "explicit_user_plan_request",
            "request": "PLEASE IMPLEMENT THIS PLAN: R15：完成 120 段试样并进行多轮 SFT 诊断",
            "teacher": {"model": "gpt-6.1-sol", "reasoning_effort": "high"},
            "generation_scope": "Complete the existing R15 120-slot pilot, including independent reviews and bounded retries",
            "input_scope": "Existing public evidence, synthetic conversations, agent contexts and the two recorded user style preferences",
            "run_fingerprint": EXPECTED_RUN, "preserved_first_12": preserved,
            "baseline_release_sha256": file_hash(ROOT / "data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14/manifest.json"),
            "human_review_timing": "after_training", "evaluation_scope": "development_only"})
    elif json.loads(receipt.read_text())["preserved_first_12"] != preserved:
        raise ValueError("Original accepted dialogues changed")

    def save(status, child=None):
        state.update(recorded_at=now(), status=status, recipe_id=recipe.id, controller_pid=os.getpid(),
                     controller_sha256=file_hash(__file__), worker_running=child is not None,
                     worker_pids=[os.getpid(), child] if child else [], progress=snapshot())
        write_json(state_path, state)
        current = json.loads((DATA / "status.json").read_text())
        current.update(status=status, recorded_at=state["recorded_at"], controller_pid=os.getpid(),
                       controller_sha256=state["controller_sha256"], worker_running=state["worker_running"],
                       worker_pids=state["worker_pids"], user_style_generated=state["progress"]["accepted"],
                       completion_progress=str(state_path.relative_to(ROOT)), controller_status=status)
        write_json(DATA / "status.json", current)
        write_json(DATA / "resume-checkpoint.json", current)

    def execute(label, arguments):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = WORKSPACE / "logs" / f"completion-{label}-{stamp}.log"
        with log.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen([str(ROOT / ".venv/bin/persona-loom"), *map(str, arguments)],
                                     stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
            save(label, child.pid)
            code = child.wait()
        stage = {"stage": label, "returncode": code, "log": str(log.relative_to(ROOT)), "finished_at": now()}
        state["stages"].append(stage)
        save(label + "_finished")
        print(json.dumps(stage), flush=True)
        if code:
            raise RuntimeError(f"{label} failed; see {log}")

    try:
        save("r15_completion_started")
        for target in (24, 60, 120):
            with Store(WORKSPACE, read_only=True) as store:
                expected = {s["id"] for s in quota_slots(recipe)[:target]}
                accepted = {r["plan"]["id"] for r in store.objects("accepted")}
                missing = expected - accepted
            if missing:
                execute(f"generate-{target}", ["generate", WORKSPACE, RECIPE, TEACHER,
                    "--persona-id", PERSONA, "--max-new", len(missing), "--concurrency", 2,
                    "--max-inflight", 2, "--factory-python", FACTORY, "--model", MODEL, "--resume"])
                with Store(WORKSPACE, read_only=True) as store:
                    missing = expected - {r["plan"]["id"] for r in store.objects("accepted")}
                if missing:
                    state["missing_slots"] = sorted(missing)
                    raise RuntimeError("Milestone incomplete; preserve failures and stop before later slots")
            audit = OUTPUT / f"audit-{target}"
            if not audit.exists():
                execute(f"audit-{target}", ["pilot-audit", WORKSPACE, RECIPE, "--target-count", target,
                    "--factory-python", FACTORY, "--model", MODEL, "--output", audit])
            report = json.loads((audit / "report.json").read_text())
            if not report["checkpoint_complete"] or not report["factory_labels_verified"]:
                raise ValueError("Milestone audit did not pass")
        if not RELEASE.exists():
            execute("publish", ["publish", WORKSPACE, RECIPE, RELEASE, "--persona-id", PERSONA,
                               "--factory-python", FACTORY, "--model", MODEL])
        manifest = verify_release(RELEASE)
        if not manifest.complete:
            raise ValueError("Published R15 is incomplete")
        state["release"] = str(RELEASE.relative_to(ROOT))
        state["release_manifest_sha256"] = file_hash(RELEASE / "manifest.json")
        save("r15_120_published_awaiting_diagnostic_sft")
    except BaseException as exc:
        state["error"] = type(exc).__name__ + ": " + str(exc)
        save("r15_completion_stopped_saved")
        raise


if __name__ == "__main__":
    main()
