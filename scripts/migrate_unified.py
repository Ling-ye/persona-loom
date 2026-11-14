"""Inventory the dirty workspace and import owned Factory helpers without deletion."""
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
workspace = root.parent
backup = root / "workspace/migration-unified-v1"
backup.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if not (backup / "inventory.json").exists():
    files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root).decode().split("\0")
    inventory = {p: sha(root / p) for p in files if p and (root / p).is_file()}
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root).decode()
    with tarfile.open(backup / "source-before.tar.gz", "w:gz") as archive:
        for p in inventory:
            archive.add(root / p, arcname=p, recursive=False)
    assets = {}
    for base in (workspace / "llm-training-assets/artifacts/releases", workspace / "llama-factory/project/state"):
        for p in base.rglob("*"):
            if p.is_file() and p.suffix in {".json", ".md", ".yaml", ".html"}:
                assets[str(p.relative_to(workspace))] = sha(p)
    (backup / "inventory.json").write_text(json.dumps({"files": inventory, "assets": assets, "git_status": status}, ensure_ascii=False, indent=2))
branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=root).decode().strip()
if branch != "codex/unified-persona-loom":
    subprocess.run(["git", "switch", "-c", "codex/unified-persona-loom"], cwd=root, check=True)
source = workspace / "llama-factory/project"
for src, dst in [(source / "src/lf_tools", root / "src/lf_tools"),
                 (source / "tests", root / "tests/lf_tools"),
                 (source / "environments", root / "environments"),
                 (source / "configs", root / "presets/legacy-factory/configs"),
                 (source / "state", root / "presets/legacy-factory/state")]:
    if not dst.exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copyfile(source / "LICENSE", root / "src/lf_tools/LICENSE")
(root / "docs/history").mkdir(parents=True, exist_ok=True)
if not (root / "docs/history/README-before-unification.md").exists():
    shutil.copyfile(root / "README.md", root / "docs/history/README-before-unification.md")
print(json.dumps({"branch": "codex/unified-persona-loom", "snapshot": str(backup)}))
