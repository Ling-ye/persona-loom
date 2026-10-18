"""Token statistics in the actual Factory environment, without importing torch here."""
import json
import subprocess
from pathlib import Path


def counts(factory_python, model, *, texts=(), conversations=()):
    request = {"texts": list(texts), "conversations": list(conversations), "model": str(Path(model).resolve())}
    process = subprocess.run(
        [str(factory_python), str(Path(__file__).with_name("token_worker.py"))],
        input=json.dumps(request, ensure_ascii=False), capture_output=True, text=True, encoding="utf-8", timeout=300)
    if process.returncode:
        raise ValueError("Tokenizer worker failed: " + process.stderr[-2000:])
    return json.loads(process.stdout)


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
