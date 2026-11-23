"""One resident chat process owned by the local workbench."""

import socket
import subprocess
from contextlib import suppress
from dataclasses import dataclass, field
from threading import Lock, Thread
from typing import BinaryIO
from uuid import uuid4

from .chat_worker import recv_frame, send_frame
from .contracts import RunSpec, assets_root
from .training import environment, resolve_factory


@dataclass(frozen=True)
class PreviewStatus:
    phase: str = "stopped"
    role: str = ""
    version: str = ""
    message: str = ""


@dataclass
class _Preview:
    role: str
    version: str
    phase: str = field(default="starting", init=False)
    message: str = field(default="", init=False)
    process: subprocess.Popen | None = field(default=None, init=False)
    channel: socket.socket | None = field(default=None, init=False)
    stream: BinaryIO | None = field(default=None, init=False)


class ModelPreview:
    def __init__(self, workbench):
        self.work = workbench
        self._active = None
        self._state = Lock()
        self._controls = Lock()
        self._closed = False

    def status(self):
        with self._state:
            active = self._active
            if active is None:
                return PreviewStatus()
            return PreviewStatus(active.phase, active.role, active.version, active.message)

    def start(self, role, version, *, previous=("", "")):
        selected = self.work.catalog.version(role, version)
        if not self.work.catalog.has_model_files(selected):
            raise ValueError("所选版本缺少模型文件，请查看详情。")
        with self._controls:
            if self._closed:
                raise ValueError("工作台正在关闭。")
            with self._state:
                active = self._active
                if active and active.phase != "failed":
                    if (active.role, active.version) == (role, version) and active.phase != "stopping":
                        return
                    if (active.role, active.version) != tuple(previous):
                        raise ValueError("运行中的版本已变化，请核对后再切换。")
                    if active.phase != "ready":
                        raise ValueError("请等待当前操作结束，或先停止试聊。")
            if active:
                self._stop(active)
            active = _Preview(role, version)
            with self._state:
                self._active = active
            Thread(target=self._serve, args=(active,), daemon=True).start()

    def _launch(self, active, factory, python, request):
        directory = self.work.store.home / "model-previews"
        directory.mkdir(exist_ok=True)
        with self._state:
            if self._active is not active or active.phase != "starting":
                return
            reader, child = socket.socketpair()
            try:
                reader.settimeout(300)
                with child, (directory / (uuid4().hex + ".log")).open("w", encoding="utf-8") as log:
                    active.process = subprocess.Popen(
                        [str(python), "-m", "persona_loom.chat_worker", "--preview", str(child.fileno())],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=environment(factory),
                        pass_fds=(child.fileno(),),
                        start_new_session=True,
                    )
            except BaseException:
                reader.close()
                raise
            active.channel = reader
            active.stream = reader.makefile("rwb")
        send_frame(active.stream, request)
        return active.process

    def _serve(self, active):
        from lf_tools.models import identify

        try:
            version = self.work.catalog.version(active.role, active.version, verify=True)
            base = version["base"]
            if identify(base["path"])["sha256"] != base["sha256"]:
                raise ValueError("所选版本的底座指纹已变化。")
            spec = RunSpec(character=active.role, model=base["path"])
            factory, python = resolve_factory(spec)
            request = {
                "model": version,
                "quantization_bit": 4 if version.get("method") == "qlora" else None,
                "gpu_lock": str(assets_root() / "artifacts/gpu.lock"),
            }
            process = self._launch(active, factory, python, request)
            if process is None:
                return
            frame = recv_frame(active.stream)
            if not frame or frame.get("ready") is not True:
                self._fail(active, self._error(frame, loading=True))
                return
            with self._state:
                if self._active is not active or active.phase != "starting":
                    return
                active.phase = "ready"
            process.wait()
            with self._state:
                generating = active.phase == "generating"
            if not generating:
                self._fail(active, "试聊进程已退出，可重新启动。")
        except ValueError as exc:
            self._fail(active, str(exc))
        except (OSError, RuntimeError, subprocess.SubprocessError):
            self._fail(active, "模型加载中断，可重新启动。详细信息见本机试聊日志。")

    def _error(self, frame, *, loading=False):
        error = (frame or {}).get("error")
        if error == "gpu_busy":
            return self.work.gpu_usage() or "显卡正在运行另一项任务。"
        if error == "oom":
            return "显存不足。请释放其他进程占用的显存后重试。"
        if loading:
            return "模型加载失败，可重试。详细信息见本机试聊日志。"
        return "推理进程中断，可重新启动。详细信息见本机试聊日志。"

    def _dispose(self, active):
        if active.channel:
            with suppress(OSError):
                active.channel.shutdown(socket.SHUT_RDWR)
        if active.process and active.process.poll() is None:
            active.process.terminate()
            try:
                active.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                active.process.kill()
                active.process.wait(timeout=4)
        if active.stream:
            with suppress(OSError):
                active.stream.close()
        if active.channel:
            active.channel.close()

    def _stop(self, active):
        with self._state:
            active.phase = "stopping"
        self._dispose(active)
        with self._state:
            self._active = None

    def _fail(self, active, reason):
        with self._controls:
            with self._state:
                if self._active is not active or active.phase == "failed":
                    return
                active.phase = "stopping"
            self._dispose(active)
            with self._state:
                active.phase = "failed"
                active.message = reason

    def stop(self, *, expected=None):
        with self._controls:
            with self._state:
                active = self._active
            if active:
                if expected is not None and (active.role, active.version) != tuple(expected):
                    raise ValueError("运行中的版本已变化，请核对后再停止。")
                self._stop(active)

    def close(self):
        with self._controls:
            self._closed = True
            if self._active:
                self._stop(self._active)

    def chat(self, role, version, text):
        if not text.strip():
            raise ValueError("请输入消息。")
        old = self.work.catalog.conversation(role, version)
        messages = [*old, {"role": "user", "content": text.strip()}]
        with self._state:
            active = self._active
            if not active or (active.role, active.version, active.phase) != (role, version, "ready"):
                raise ValueError("请先启动所选版本，并等待模型就绪。")
            active.phase = "generating"
        try:
            send_frame(active.stream, {"messages": messages})
            frame = recv_frame(active.stream)
        except (OSError, ValueError):
            frame = None
        if not frame or "error" in frame:
            self._fail(active, self._error(frame))
            raise ValueError(self.status().message or "试聊已停止。")
        with self._state:
            if self._active is not active or active.phase != "generating":
                raise ValueError("试聊已停止或切换。")
            try:
                if "invalid" in frame:
                    raise ValueError(frame["invalid"])
                messages.append({"role": "assistant", "content": frame["text"]})
                self.work.catalog.save_chat(role, version, old, messages)
            finally:
                active.phase = "ready"
        if active.process.poll() is not None:
            self._fail(active, "试聊进程已退出，可重新启动。")
        return messages
