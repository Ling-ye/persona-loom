"""Install the pinned official CLI into the ignored project runtime, leaving global installs alone."""
import hashlib
import io
import tarfile
from pathlib import Path

import httpx

VERSION = "0.160.0"
URL = f"https://github.com/openai/codex/releases/download/rust-v{VERSION}/codex-x86_64-pc-windows-msvc.exe.tar.gz"
SHA256 = "3927169c5f287cbb0fac256c43972e987b7383b5d661efd3d7727df18a95ec5a"
root = Path(__file__).resolve().parents[1] / "workspace" / "runtime" / VERSION
root.mkdir(parents=True, exist_ok=True)
binary = root / "codex.exe"
if not binary.exists():
    response = httpx.get(URL, follow_redirects=True, timeout=180)
    response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("Official release checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(".exe")]
        if len(members) != 1:
            raise RuntimeError("Unexpected archive layout")
        binary.write_bytes(archive.extractfile(members[0]).read())
    binary.chmod(0o755)
print(binary)
