"""Isolate the original evidence and review before importing user-supplied lyrics."""
import json
import shutil
import sqlite3
from pathlib import Path

import yaml

from persona_data.models import digest
from persona_data.quality import atomic_json

root = Path(__file__).resolve().parents[1]
old, new = root / "workspace/isekaijoucho-v3", root / "workspace/isekaijoucho-v4"
new.mkdir(parents=True, exist_ok=True)
if not (new / "corpus.sqlite").exists():
    with sqlite3.connect(old / "corpus.sqlite") as src, sqlite3.connect(new / "corpus.sqlite") as dst:
        src.backup(dst)
shutil.copytree(old / "raw", new / "raw", dirs_exist_ok=True)
shutil.copytree(old / "songs", new / "songs", dirs_exist_ok=True)
config = yaml.safe_load((root / "configs/isekaijoucho-v3.yaml").read_text())
config["workspace"] = "../workspace/isekaijoucho-v4"
config["sources"].append({"id": "user_lyrics", "channel": "local", "adapter": "local_import",
                          "enabled": True, "seeds": [], "usages": [], "attribution": "unknown",
                          "options": {"content_type": "lyrics", "input_origin": "user_supplied_file"}})
config["generation"]["batch_size"] = 10
config["generation"]["parallel_batches"] = 3
(root / "configs/isekaijoucho-v4.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
source_review = old / "reviews/9649b2df49b4563548bfcfa5/review.json"
target_review = new / "input/body_review.json"
target_review.parent.mkdir(exist_ok=True)
if not target_review.exists():
    shutil.copy2(source_review, target_review)
prep = new / "preparation.json"
if not prep.exists():
    atomic_json(prep, {"base_build": "9649b2df49b4563548bfcfa5",
                       "prior_database": str(old / "corpus.sqlite"),
                       "prior_database_sha256": digest((old / "corpus.sqlite").read_bytes()),
                       "body_review_sha256": digest(source_review.read_bytes())})
print(json.dumps({"workspace": str(new), "body_count": len(json.loads(target_review.read_text()))}))
