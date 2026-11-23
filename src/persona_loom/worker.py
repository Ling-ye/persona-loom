"""One detached process executes exactly one already-authorized stage."""
import json
import os
import signal
import sys
from .layers import execute
from .state import RunStore


def main():
    home, run_id, lease = sys.argv[1:]
    registry = RunStore(home)
    registry.attach(run_id, lease)
    def stop(*_):
        raise KeyboardInterrupt("Cancellation requested")
    signal.signal(signal.SIGTERM, stop)
    try:
        result = execute(registry, run_id)
        on_commit = None
        if result.stage == "evaluate":
            from .catalog import Catalog, put_assessment
            from .model_actions import assessment
            entry = assessment(Catalog(registry),registry.get(run_id))
            on_commit = lambda db: put_assessment(db,entry)
        registry.finish(run_id, lease, result,on_commit=on_commit)
    except KeyboardInterrupt:
        registry.fail(run_id, lease, "用户取消；完成产物已保留。", status="cancelled")
    except Exception as exc:
        from persona_data.models import AdapterError
        # Exceptions from HTTP libraries may embed headers; expose only safe application errors.
        error = str(exc) if isinstance(exc, (ValueError, AdapterError, RuntimeError)) else type(exc).__name__
        for key in (os.environ.get("OPENAI_API_KEY"), os.environ.get("HF_TOKEN")):
            if key:
                error = error.replace(key, "[redacted]")
        registry.fail(run_id, lease, error)
        print(json.dumps({"stage_failed": True, "error": error}, ensure_ascii=False), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
