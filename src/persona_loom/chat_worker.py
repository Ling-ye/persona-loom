"""Load a Factory model in the GPU environment, for one reply or a local session."""

import json
import os
import select
import signal
import socket
import sys
import traceback
from pathlib import Path
from threading import Thread

from lf_tools.input_policy import assert_inference_input
from persona_data.loom.store import write_json

from .recording_selection import has_runaway_repetition


def validate_history(messages):
    if not isinstance(messages, list) or len(messages) % 2 != 1 or any(
        not isinstance(message, dict)
        or message.get("role") != ("user" if i % 2 == 0 else "assistant")
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
        for i, message in enumerate(messages)
    ):
        raise ValueError("聊天需要交替的用户与助手消息，以用户消息结束。")


def send_frame(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n")
    stream.flush()


def recv_frame(stream):
    line = stream.readline()
    return json.loads(line) if line else None


def load_model(request):
    from llamafactory.chat import ChatModel

    version = request["model"]
    args = {
        "model_name_or_path": version["base"]["path"],
        "adapter_name_or_path": version["adapter"],
        "template": version["base"]["template"],
        "enable_thinking": False,
        "infer_backend": "huggingface",
        "flash_attn": "sdpa",
    }
    if request.get("quantization_bit"):
        args.update(quantization_bit=request["quantization_bit"], quantization_method="bnb")
    model = ChatModel(args)
    assert_inference_input("empty", [], "", model.engine.template.default_system)
    return model


def answer(model, messages):
    validate_history(messages)
    assert_inference_input("empty", messages, "", model.engine.template.default_system)
    limit = 384
    for recovery in (False, True):
        options = {"repetition_penalty": 1.18} if recovery else {}
        reply = model.chat(messages, system="", max_new_tokens=limit, do_sample=False, **options)[0]
        text = reply.response_text
        if not isinstance(text, str) or not text.strip():
            raise ValueError("模型返回了空回复，可重试。")
        if has_runaway_repetition(text, reply.finish_reason, reply.response_length, limit):
            continue
        if recovery and reply.finish_reason != "stop" and reply.response_length >= limit:
            raise ValueError("重新生成的回复仍未说完，本轮未保存。")
        return text
    raise ValueError("模型重新生成后仍在复读，本轮未保存。")


def watch_parent(channel):
    # Peer shutdown also wakes this thread during weight loading or GPU inference.
    ended = select.poll()
    ended.register(channel, select.POLLHUP | select.POLLERR | getattr(select, "POLLRDHUP", 0))
    ended.poll()
    os.kill(os.getpid(), signal.SIGTERM)


def serve_preview(fd):
    from contextlib import ExitStack

    from lf_tools.artifacts import gpu_lock

    with socket.socket(fileno=fd) as channel, channel.makefile("rwb") as stream, ExitStack() as stack:
        Thread(target=watch_parent, args=(channel,), daemon=True).start()
        request = recv_frame(stream)
        if request is None:
            return
        try:
            stack.enter_context(gpu_lock(request["gpu_lock"]))
        except RuntimeError:
            send_frame(stream, {"error": "gpu_busy"})
            return
        phase = "load"
        try:
            model = load_model(request)
            print(json.dumps({"event": "model_loaded", "version": request["model"]["id"], "pid": os.getpid()}),
                  flush=True)
            send_frame(stream, {"ready": True})
            phase = "reply"
            while (turn := recv_frame(stream)) is not None:
                try:
                    text = answer(model, turn["messages"])
                except ValueError as exc:
                    send_frame(stream, {"invalid": str(exc)})
                    continue
                send_frame(stream, {"text": text})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - report GPU engine failures across the process boundary
            traceback.print_exc()
            error = "oom" if "out of memory" in str(exc).lower() else phase
            send_frame(stream, {"error": error})


def main():
    if sys.argv[1] == "--preview":
        serve_preview(int(sys.argv[2]))
        return
    root = Path(sys.argv[1])
    request = json.loads((root / "request.json").read_text())
    messages = request["messages"]
    model = load_model(request)
    try:
        text = answer(model, messages)
    except ValueError as exc:
        response = {"invalid": str(exc)}
    else:
        response = {"text": text, "system": "", "messages": messages}
    write_json(root / "response.json", response)


if __name__ == "__main__":
    main()
