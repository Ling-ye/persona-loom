"""Freeze the approved 100-sample database before adding another 100."""
import json
import shutil
import sqlite3
from pathlib import Path

import yaml
from persona_data.models import digest
from persona_data.quality import atomic_json

root = Path(__file__).resolve().parents[1]
old, new = root / "workspace/isekaijoucho-v4", root / "workspace/isekaijoucho-v5"
new.mkdir(parents=True, exist_ok=True)
if not (new / "corpus.sqlite").exists():
    with sqlite3.connect(old / "corpus.sqlite") as src, sqlite3.connect(new / "corpus.sqlite") as dst:
        src.backup(dst)
for folder in ("raw", "lyrics", "songs", "evaluation"):
    shutil.copytree(old / folder, new / folder, dirs_exist_ok=True)
config = yaml.safe_load((root / "configs/isekaijoucho-v4.yaml").read_text())
config["workspace"] = "../workspace/isekaijoucho-v5"
config["generation"]["target_samples"] = 200
config["generation"]["discovery_search"] = False
(root / "configs/isekaijoucho-v5.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
prep = new / "preparation.json"
if not prep.exists():
    atomic_json(prep, {"approved_build": "15880d9054968715d9212e36",
                      "prior_database": str(old / "corpus.sqlite"),
                      "prior_database_sha256": digest((old / "corpus.sqlite").read_bytes()),
                      "prior_review_sha256": digest((old / "reviews/15880d9054968715d9212e36/review.json").read_bytes())})
print(json.dumps({"workspace": str(new), "target": 200}))
