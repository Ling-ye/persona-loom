"""One detached process executes exactly one already-authorized stage."""
import json
import os
import signal
import sys
from contextlib import nullcontext
from pathlib import Path
from .layers import execute
from .state import RunStore
from .worker_network import windows_worker_proxy


def main():
    home, run_id, lease = sys.argv[1:]
    registry = RunStore(home)
    registry.attach(run_id, lease)
    def stop(*_):
        raise KeyboardInterrupt("Cancellation requested")
    signal.signal(signal.SIGTERM, stop)
    result = None
    try:
        while True:
            result = None
            row = registry.get(run_id)
            spec, stage = row["spec"], row["stage_name"]
            needs_network = (spec.get("teacher_backend", "openai") == "openai" or stage == "publish"
                             or stage == "research" and (spec.get("supplement_web") or
                                any(s.startswith(("https://", "http://")) for s in spec.get("sources", [])))
                             or stage in {"research", "prepare"} and spec.get("model")
                             and not Path(spec["model"]).expanduser().is_dir())
            with windows_worker_proxy() if needs_network else nullcontext():
                result = execute(registry, run_id)
            on_commit = None
            if result.stage == "evaluate":
                from .catalog import Catalog, put_assessment
                from .model_actions import assessment
                entry = assessment(Catalog(registry),registry.get(run_id))
                on_commit = lambda db: put_assessment(db,entry)
            automatic = spec.get("kind") == "dataset" and spec.get("build_mode") == "auto"
            if automatic and result.quality_passed is False:
                raise ValueError("资料不足，无法生成合格样本。"+str(result.summary.get("gaps") or result.summary.get("curriculum_gaps")))
            if automatic and stage == "dataset":
                from .catalog import Catalog
                from .dataset_versions import merged_version
                from .datasets import put_dataset
                fp = registry.fingerprint(run_id, result)
                row["results"][stage] = {"result":result.model_dump(),"fingerprint":fp}
                version = merged_version(Catalog(registry), row, fp)
                on_commit = lambda db: put_dataset(db,version)
            registry.finish(run_id, lease, result,on_commit=on_commit,automatic=automatic)
            if not automatic or stage == "dataset":
                break
    except KeyboardInterrupt:
        registry.fail(run_id, lease, "用户取消；完成产物已保留。", status="cancelled")
    except Exception as exc:
        from persona_data.models import AdapterError
        # Exceptions from HTTP libraries may embed headers; expose only safe application errors.
        error = str(exc) if isinstance(exc, (ValueError, AdapterError, RuntimeError)) else type(exc).__name__
        for key in (os.environ.get("OPENAI_API_KEY"), os.environ.get("HF_TOKEN")):
            if key:
                error = error.replace(key, "[redacted]")
        registry.fail(run_id, lease, error, result=result)
        print(json.dumps({"stage_failed": True, "error": error}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
