"""Token statistics in the actual Factory environment, without importing torch here."""
import json
import os
import select
import subprocess
import tempfile
from pathlib import Path


def worker_environment(factory_python):
    env = os.environ.copy()
    factory_root = Path(factory_python).absolute().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(factory_root / "project/src"), str(factory_root / "src"),
                                       env.get("PYTHONPATH", "")])
    env["HF_HUB_OFFLINE"] = "1"
    return env


def counts(factory_python, model, *, texts=(), conversations=(), records=()):
    request = {"texts": list(texts), "conversations": list(conversations), "records": list(records),
               "model": str(Path(model).resolve())}
    process = subprocess.run(
        [str(factory_python), str(Path(__file__).with_name("token_worker.py"))],
        input=json.dumps(request, ensure_ascii=False) + "\n", capture_output=True, text=True, encoding="utf-8",
        env=worker_environment(factory_python), timeout=300)
    if process.returncode:
        raise OSError("Factory encoder worker failed: " + process.stderr[-2000:])
    result = json.loads(process.stdout)
    if "error" in result:
        raise OSError("Factory encoder failed: " + result["error"])
    return result


class FactoryCounter:
    """Reuse the real Factory encoder; each request has a bounded response wait (WSL/POSIX)."""
    def __init__(self, factory_python, model):
        self.model = str(Path(model).resolve())
        self.errors = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        self.process = subprocess.Popen(
            [str(factory_python), str(Path(__file__).with_name("token_worker.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding="utf-8", env=worker_environment(factory_python), bufsize=1)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.errors.close()

    def __call__(self, messages):
        rows = [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]
        request = {"model": self.model, "texts": [], "conversations": [rows]}
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], 300)[0]:
            self.process.kill()
            raise OSError("Factory encoder timed out")
        line = self.process.stdout.readline()
        if not line:
            self.errors.seek(0)
            raise OSError("Factory encoder stopped: " + self.errors.read()[-2000:])
        result = json.loads(line)
        if "error" in result:
            raise OSError("Factory encoder failed: " + result["error"])
        return result["conversations"][0]


def record_counts(factory_python, model, records):
    texts, conversations = set(), []
    for r in records:
        conversations.append([m.model_dump() for m in r.messages])
        replies = [m.content for m in r.messages if m.role == "assistant"]
        for i in r.supervised_assistant_indices:
            lyric = r.annotations[i].lyric_text or ""
            texts.add(lyric)
            texts.add(replies[i].replace(lyric, "") if lyric else replies[i])
    texts = sorted(texts)
    result = counts(factory_python, model, texts=texts, conversations=conversations)
    return dict(zip(texts, result["texts"], strict=True)), dict(zip([r.id for r in records], result["conversations"], strict=True))
