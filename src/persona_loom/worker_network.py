"""Reach an already-configured Windows loopback HTTP proxy from a WSL worker."""

import os
import shutil
import socket
import socketserver
import subprocess
import threading
from contextlib import ExitStack, contextmanager
from urllib.parse import urlsplit, urlunsplit

# Interop forwards the accepted socket as stdin/stdout to the Windows process.
# Its only destination is the loopback proxy port already selected by the user.
_WINDOWS_STREAM = """
const stream = require("node:net").connect(Number(process.argv[1]), "127.0.0.1");
stream.on("error", () => process.exit(1));
process.stdin.on("error", () => stream.destroy());
process.stdout.on("error", () => stream.destroy());
process.stdin.pipe(stream).pipe(process.stdout);
stream.on("end", () => process.stdin.destroy());
"""


class _ProxyRelay(socketserver.ThreadingTCPServer):
    daemon_threads = True


@contextmanager
def windows_worker_proxy():
    if not (os.environ.get("WSL_INTEROP") or os.environ.get("WSL_DISTRO_NAME")):
        yield
        return
    node = shutil.which("node.exe")
    relays, original = {}, {}
    with ExitStack() as stack:
        stack.callback(os.environ.update, original)
        for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            value = os.environ.get(name)
            if not value or not node:
                continue
            proxy = urlsplit(value)
            if proxy.scheme != "http" or proxy.hostname not in {"localhost", "127.0.0.1"}:
                continue
            port = proxy.port or 80
            if port not in relays:
                try:
                    with socket.create_connection((proxy.hostname, port), timeout=0.5):
                        relays[port] = None
                except OSError:
                    relays[port] = stack.enter_context(_relay(node, port))
            if relays[port] is not None:
                auth, sep, _ = proxy.netloc.rpartition("@")
                host = f"{auth}{sep}127.0.0.1:{relays[port]}"
                original[name] = value
                os.environ[name] = urlunsplit(proxy._replace(netloc=host))
        yield


@contextmanager
def _relay(node, port):
    class Stream(socketserver.BaseRequestHandler):
        def handle(self):
            clean = {
                k: v
                for k, v in os.environ.items()
                if k not in {"OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
            }
            subprocess.run(
                [node, "-e", _WINDOWS_STREAM, str(port)],
                stdin=self.request,
                stdout=self.request,
                stderr=subprocess.DEVNULL,
                env=clean,
                check=False,
            )

    with _ProxyRelay(("127.0.0.1", 0), Stream) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()
