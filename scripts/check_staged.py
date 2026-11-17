"""Review only staged blobs; never print credential-like contents."""
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
names = subprocess.check_output(["git","diff","--cached","--name-only","--diff-filter=ACMR","-z"],cwd=root).decode().split("\0")
problems = []
total = 0
for name in filter(None,names):
    data = subprocess.check_output(["git","show",":"+name],cwd=root)
    total += len(data)
    if re.search(rb"(?:sk-[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,})",data):
        problems.append((name,"credential-shaped literal"))
    if name.startswith(("workspace/",".venv","artifacts/")) or name.endswith((".safetensors",".sqlite",".sqlite3",".db",".env")):
        problems.append((name,"runtime asset"))
print({"staged_files":len(list(filter(None,names))),"staged_bytes":total,"problems":problems})
assert not problems, "Inspect listed paths before publication; contents intentionally withheld."
