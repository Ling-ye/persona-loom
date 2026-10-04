"""Create an isolated review workspace. Does not download or retain lyric bodies."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup

from persona_data.models import Document, RawDocument, Reference, digest, load_config, now
from persona_data.store import Store

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "workspace"
NEW = OLD / "isekaijoucho-v3"


def prepare():
    NEW.mkdir(parents=True, exist_ok=True)
    if not (NEW / "corpus.sqlite").exists():
        with sqlite3.connect(OLD / "corpus.sqlite") as source, sqlite3.connect(NEW / "corpus.sqlite") as target:
            source.backup(target)
    shutil.copytree(OLD / "raw", NEW / "raw", dirs_exist_ok=True)
    cfg_data = yaml.safe_load((ROOT / "configs/isekaijoucho.yaml").read_text())
    cfg_data["workspace"] = "../workspace/isekaijoucho-v3"
    cfg_data["generation"].update(target_samples=100, batch_size=10, parallel_batches=3)
    cfg_data["sources"].append({
        "id": "piapro_catalog", "channel": "web", "adapter": "web_public",
        "enabled": False, "seeds": ["https://piapro.jp/isekaijoucho/content_list/text/1?category_id=7"],
        "attribution": "staff", "usages": [],
        "options": {"metadata_only": True, "lyrics_text_available": False},
    })
    config_path = ROOT / "configs/isekaijoucho-v3.yaml"
    config_path.write_text(yaml.safe_dump(cfg_data, allow_unicode=True, sort_keys=False))
    cfg = load_config(config_path)
    store = Store(NEW)
    store.configure(cfg)
    catalog_path = NEW / "songs" / "catalog.json"
    if catalog_path.exists():
        songs = json.loads(catalog_path.read_text())["songs"]
    else:
        songs = {}
        with httpx.Client(timeout=40, follow_redirects=True) as client:
            # Only two user-specified listing pages. No lyric work bodies are retained.
            for page in (1, 2):
                url = f"https://piapro.jp/isekaijoucho/content_list/text/{page}?category_id=7"
                response = client.get(url)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")
                for anchor in soup.select("a[href]"):
                    match = re.fullmatch(r"/t/([\w-]+)", anchor["href"])
                    title = anchor.select_one(".tmblist_list_title")
                    if not match or title is None:
                        continue
                    key = match.group(1)
                    songs[key] = {
                        "work_id": key, "title": title.get_text(strip=True),
                        "url": "https://piapro.jp/t/" + key, "publisher": "ヰ世界情緒",
                        "discovered_from": url, "lyricist": None,
                        "license_status": "per_work_review_required",
                        "text_status": "not_downloaded", "full_text": None,
                    }
        songs = list(songs.values())
        catalog_path.parent.mkdir(exist_ok=True)
        catalog_path.write_text(json.dumps({
            "metadata_only": True, "created_at": now(), "songs": songs,
            "downloaded_lyrics": 0,
            "limitation": "Full lyric texts have not been supplied or downloaded; listing metadata is not lyric evidence.",
            "terms_url": "https://piapro.jp/user_agreement/",
        }, ensure_ascii=False, indent=2))
    for song in songs:
        raw = json.dumps(song, ensure_ascii=False).encode()
        doc = Document(identity="piapro:" + song["work_id"], url=song["url"],
                       title=song["title"], author=song["publisher"], language="ja",
                       text=song["title"], metadata={"content_type": "song_catalog", **song})
        store.save_document(cfg.character.id, "piapro_catalog", doc,
                            RawDocument(reference=Reference(url=song["url"]), data=raw, mime="application/json"))
    # Add only explicitly attributed public interaction paragraphs missed by the broad first extractor.
    for row in store.selected_documents(cfg):
        if row["document"]["url"] != "https://panora.tokyo/archives/89767":
            continue
        text = row["document"]["text"]
        anchors = [
            ("いい意味でみんなの印象は変わってない", "本人说明花譜、春猿火、理芽和幸祜的印象及亲近称呼。"),
            ("それはあると思います。プライベート", "本人公开回忆与春猿火、花譜制作刨冰，以及理芽邀大家玩游戏；不能改成当前活动。"),
        ]
        for marker, meaning in anchors:
            pos = text.find(marker)
            if pos < 0:
                continue
            end = text.find("──", pos)
            quote = text[pos:end if end >= 0 else pos + 700].strip()[:850]
            store.put_evidence(cfg.character.id, row["id"], {
                "kind": "facts", "quote": quote, "meaning": meaning, "speaker": cfg.character.name,
                "attribution": "first_person", "confidence": 5, "offset": pos, "end": pos + len(quote),
                "url": row["document"]["url"], "source_ids": row["source_ids"],
                "curation": "verified_contiguous_interview_answer",
            })
    report = {"workspace": str(NEW), "database": str(NEW / "corpus.sqlite"),
              "song_catalog_entries": len(songs), "downloaded_lyrics": 0,
              "base_build": "df53aae4e8145a5be4e7acb6",
              "original_database_sha256": digest((OLD / "corpus.sqlite").read_bytes())}
    (NEW / "preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    store.close()
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    prepare()
