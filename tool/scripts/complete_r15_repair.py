"""Complete the approved R15 opening revision and publish DATA ONLY."""
import json
import os
import sqlite3
import subprocess
from pathlib import Path

from persona_data.loom.cli import recipe_at
from persona_data.loom.pilot import progress, quota_slots
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, write_json, writer_lock
from persona_data.models import digest, now

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "workspace/loom-pilot-v2-r15"
WORKSPACE = ROOT / "workspace/loom-pilot-v2-r15-repair-v1"
SOURCE_RECIPE = ROOT / "tool/configs/loom-pilot-v2-r15.yaml"
RECIPE = ROOT / "tool/configs/loom-pilot-v2-r15-repair-v1.yaml"
TEACHER = ROOT / "tool/configs/isekaijoucho-pilot-teacher-r8.yaml"
FACTORY = ROOT.parent / "llama-factory/.venv/bin/python"
MODEL = ROOT.parent / "llm-training-assets/models/Qwen3.5-4B"
DATA = ROOT / "data/Isekaijoucho/pilot-v2"
APPROVAL = DATA / "r15-completion-v1/slot-validation-0003-repair-approval.json"
OUTPUT = DATA / "r15-repair-v1"
RELEASE = ROOT / "data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r15-repair-v1"
PERSONA = "isekaijoucho-pilot-v2-d70a058c897b"


def snapshot_source():
    source_recipe = recipe_at(SOURCE_RECIPE)
    approval = json.loads(APPROVAL.read_text())
    with writer_lock(SOURCE), Store(SOURCE, read_only=True) as source:
        binding = source.get("run_binding", source_recipe.id)
        if binding["id"] != approval["source_run_fingerprint"]:
            raise ValueError("Source run differs from user approval")
        accepted = {r["plan"]["id"]: digest(r) for r in source.objects("accepted")
                    if r["plan"]["id"].startswith(source_recipe.id + ":")}
        slots = {s["id"] for s in quota_slots(source_recipe)}
        if slots - set(accepted) != {approval["source_plan_id"]}:
            raise ValueError("Wait for every other source slot; this repair covers exactly one missing slot")
        preservation = json.loads((DATA / "r15-completion-v1/execution-scope.json").read_text())["preserved_first_12"]
        if any(accepted.get(key) != value for key, value in preservation.items()):
            raise ValueError("The original first 12 accepted records changed")
        receipt = {"source_run_fingerprint": binding["id"], "source_accepted": accepted,
                   "approval_sha256": file_hash(APPROVAL), "preserved_first_12": preservation}
        path = WORKSPACE / "source-snapshot.json"
        if path.exists():
            if json.loads(path.read_text()) != receipt:
                raise ValueError("Source snapshot changed; create a new repair version")
            return
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        if (WORKSPACE / "loom.sqlite").exists():
            raise ValueError("An unverified target database already exists")
        temporary = WORKSPACE / "snapshot.sqlite.tmp"
        with sqlite3.connect(temporary) as destination:
            source.connection.backup(destination)
        temporary.rename(WORKSPACE / "loom.sqlite")
        write_json(path, receipt)


def main():
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot_source()
    recipe = recipe_at(RECIPE)
    path = OUTPUT / "progress.json"
    state = json.loads(path.read_text()) if path.exists() else {"stages": []}
    (WORKSPACE / "logs").mkdir(exist_ok=True)

    def save(status, pid=None):
        with Store(WORKSPACE, read_only=True) as store:
            current = progress(store, recipe, persist=False)
        state.update(status=status, recorded_at=now(), progress=current, recipe_id=recipe.id,
                     controller_sha256=file_hash(__file__), worker_running=pid is not None,
                     worker_pids=[os.getpid(), pid] if pid else [], sft_started=False,
                     boundary="Complete, save and upload data; SFT deferred by explicit user request")
        write_json(path, state)
        global_state = json.loads((DATA / "status.json").read_text())
        global_state.update(status=status, recorded_at=state["recorded_at"],
                            recipe_id=recipe.id, workspace=str(WORKSPACE.relative_to(ROOT)),
                            controller_pid=os.getpid(), controller_sha256=state["controller_sha256"],
                            active_workspace=str(WORKSPACE.relative_to(ROOT)),
                            completion_progress=str(path.relative_to(ROOT)), user_style_generated=current["accepted"],
                            worker_running=state["worker_running"], worker_pids=state["worker_pids"], sft_started=False)
        if state.get("release"):
            global_state.update(release=state["release"], release_manifest_sha256=state["release_manifest_sha256"])
        write_json(DATA / "status.json", global_state)
        write_json(DATA / "resume-checkpoint.json", global_state)

    def execute(label, args):
        log = WORKSPACE / "logs" / (label + "-" + now().replace(":", "-") + ".log")
        with log.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen([str(ROOT / ".venv/bin/persona-loom"), *map(str, args)],
                                     cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            save(label, child.pid)
            code = child.wait()
        stage = {"stage": label, "returncode": code, "log": str(log.relative_to(ROOT)), "finished_at": now()}
        state["stages"].append(stage)
        save(label + "_finished")
        print(json.dumps(stage), flush=True)
        if code:
            raise RuntimeError(f"{label} failed; see {log}")

    try:
        source_audit = OUTPUT / "original-r15-119-audit"
        if not source_audit.exists():
            execute("audit-original-119", ["pilot-audit", SOURCE, SOURCE_RECIPE, "--target-count", 120,
                    "--factory-python", FACTORY, "--model", MODEL, "--output", source_audit])
        execute("prepare-revision", ["repair-scenario-version", WORKSPACE, SOURCE_RECIPE, RECIPE, TEACHER,
                APPROVAL, "--persona-id", PERSONA])
        with Store(WORKSPACE, read_only=True) as store:
            complete = progress(store, recipe, persist=False)["complete"]
        if not complete:
            execute("generate-revised-slot", ["generate", WORKSPACE, RECIPE, TEACHER, "--persona-id", PERSONA,
                    "--max-new", 1, "--concurrency", 2, "--max-inflight", 2,
                    "--factory-python", FACTORY, "--model", MODEL, "--resume"])
        with Store(WORKSPACE, read_only=True) as store:
            if not progress(store, recipe, persist=False)["complete"]:
                raise ValueError("Repair is incomplete; preserve results and do not publish")
        audit = OUTPUT / "audit-120"
        if not audit.exists():
            execute("audit-120", ["pilot-audit", WORKSPACE, RECIPE, "--target-count", 120,
                    "--factory-python", FACTORY, "--model", MODEL, "--output", audit])
        checked = json.loads((audit / "report.json").read_text())
        if not checked["checkpoint_complete"] or not checked["factory_labels_verified"]:
            raise ValueError("Final audit did not pass")
        if not RELEASE.exists():
            execute("publish", ["publish", WORKSPACE, RECIPE, RELEASE, "--persona-id", PERSONA,
                    "--factory-python", FACTORY, "--model", MODEL])
        release = verify_release(RELEASE)
        if not release.complete:
            raise ValueError("Incomplete release")
        state.update(release=str(RELEASE.relative_to(ROOT)), release_manifest_sha256=file_hash(RELEASE / "manifest.json"))
        save("r15_120_published_sft_deferred_awaiting_upload")
    except BaseException as exc:
        state["error"] = type(exc).__name__ + ": " + str(exc)
        save("r15_repair_stopped_saved")
        raise


if __name__ == "__main__":
    main()
