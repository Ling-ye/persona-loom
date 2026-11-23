"""One physical, tool-disabled structured request with a receipt even on failure."""
import json
import os
import subprocess
import time
from pathlib import Path

from .models import AdapterError, digest, now
from .worker_profile import STRUCTURED_INSTRUCTIONS, profile_binding


def valid_usage(usage):
    if not isinstance(usage, list) or not usage:
        return False
    for row in usage:
        if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] < 0
                for k in ("input_tokens", "cached_input_tokens", "output_tokens")):
            return False
        if row["cached_input_tokens"] > row["input_tokens"]:
            return False
    return True


def generate(backend, prompt, schema, schema_json, request_hash, *, search):
    if search:
        raise AdapterError("structured_search_disabled", "Structured production workers cannot search")
    config = backend.config
    binding = profile_binding(config)
    cache = backend.workspace / "teacher" / (request_hash + ".json")
    if cache.exists():
        backend._local.receipt = {"request": request_hash, "cache_hit": True, "usage": None, **binding}
        return schema.model_validate_json(cache.read_text(encoding="utf-8"))
    print(json.dumps({"event": "teacher_request", "schema": schema.__name__, "model": config.model,
        "effort": config.reasoning_effort, "worker_profile": config.worker_profile, "at": now()}), flush=True)
    start = time.monotonic()
    with backend._staging() as folder:
        stage = Path(folder)
        schema_path, output = stage / "schema.json", stage / "output.json"
        instructions_path = stage / "worker.txt"
        schema_path.write_text(json.dumps(schema_json, ensure_ascii=False), encoding="utf-8")
        instructions_path.write_text(STRUCTURED_INSTRUCTIONS, encoding="utf-8")
        command = [
            backend.command, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--color", "never", "--json", "-m", config.model,
            "-c", f'model_reasoning_effort="{config.reasoning_effort}"',
            "-c", "model_instructions_file=" + json.dumps(backend._native(instructions_path)),
            *(["-c", f'service_tier="{config.service_tier}"', "-c", "features.fast_mode=true"]
                if config.service_tier else []),
            "-c", 'web_search="disabled"', "-c", "features.shell_tool=false",
            "-c", "features.unified_exec=false", "-c", "features.apps=false",
            "-c", "features.multi_agent=false", "-c", "features.code_mode_host=false",
            "-C", backend._native(stage), "--output-schema", backend._native(schema_path),
            "-o", backend._native(output), "-",
        ]
        use_sse = os.environ.get("PERSONA_LOOM_CODEX_SSE") == "1"
        if use_sse:
            # Same ChatGPT login and official inference endpoint, using HTTP streaming.
            command[2:2] = [
                "-c", 'model_provider="persona_http"',
                "-c", 'model_providers.persona_http.name="OpenAI"',
                "-c", 'model_providers.persona_http.base_url="https://chatgpt.com/backend-api/codex"',
                "-c", 'model_providers.persona_http.wire_api="responses"',
                "-c", 'model_providers.persona_http.requires_openai_auth=true',
                "-c", 'model_providers.persona_http.supports_websockets=false',
            ]
        staging_seconds = time.monotonic() - start
        request_start = time.monotonic()
        timed_out = False
        try:
            result = subprocess.run(command, input=prompt, encoding="utf-8", errors="replace",
                capture_output=True, timeout=config.timeout_seconds)
            stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            def text(value):
                return value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""
            stdout, stderr, returncode = text(exc.stdout), text(exc.stderr), None
        request_seconds = time.monotonic() - request_start
        events = []
        for line in stdout.splitlines():
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    events.append(item)
            except ValueError:
                pass
        usage = [e["usage"] for e in events if e.get("type") == "turn.completed"
                 and isinstance(e.get("usage"), dict)]
        known = valid_usage(usage)
        capacity = "selected model is at capacity" in (stdout + stderr).lower()
        receipt = {"request": request_hash, "cache_hit": False, **binding,
            "usage": usage if known else None, "usage_status": "measured" if known else "unknown",
            "terminal": True, "returncode": returncode, "timed_out": timed_out,
            "capacity_error": capacity, "event_types": [e.get("type") for e in events],
            "stdout_sha256": digest(stdout), "stderr_sha256": digest(stderr),
            "staging_seconds": staging_seconds, "subprocess_seconds": request_seconds,
            "requested_service_tier": config.service_tier, "effective_service_tier": None}
        if use_sse:
            receipt["transport"] = "http_sse"
        backend._local.receipt = receipt
        with backend._guard:
            with (backend.workspace / "teacher_transport.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({**receipt, "at": now()}) + "\n")
        if capacity and backend.capacity_handler:
            backend.capacity_handler()
        if timed_out or returncode or not output.exists():
            raise AdapterError("teacher_timeout" if timed_out else "teacher_unavailable",
                (stderr + "\n" + stdout)[-3000:] or "Structured teacher did not return output",
                retryable=timed_out or capacity)
        try:
            response = schema.model_validate_json(output.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise AdapterError("teacher_invalid_json", str(exc), retryable=True) from exc
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp")
    temp.write_text(response.model_dump_json(), encoding="utf-8")
    temp.replace(cache)
    with backend._guard, (backend.workspace / "teacher_calls.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"request": request_hash, "model": config.model,
            "effort": config.reasoning_effort, "search": False, "usage": usage, **binding, "at": now()}) + "\n")
    return response
