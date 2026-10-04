"""Read and audit the completed body review, without claiming missing lyrics are ready."""
import argparse
import json
from collections import Counter
from pathlib import Path

from persona_data.models import digest, load_config
from persona_data.pilot import read_recipe
from persona_data.store import Store


def audit(config_path, recipe_path):
    config = load_config(config_path)
    recipe = read_recipe(recipe_path)
    store = Store(config.workspace)
    row = store.db.execute("SELECT id FROM builds WHERE status='awaiting_lyrics_and_human_review' ORDER BY updated_at DESC LIMIT 1").fetchone()
    if row is None:
        raise ValueError("No completed body-review build")
    build = store.build(row[0])
    root = Path(config.workspace) / "reviews" / build["id"]
    manifest = json.loads((root / "manifest.json").read_text())
    reviews = json.loads((root / "review.json").read_text())
    lf = json.loads((root / "body_only/llamafactory_validation.json").read_text())
    evidence = {e["id"]: e for e in store.evidence_for(config.character.id, build["snapshot"]["versions"])}
    splits = build["snapshot"]["splits"]
    assert manifest["recipe"] == recipe
    assert len(reviews) == manifest["body_count"] == 100
    assert {r["number"] for r in reviews} == set(range(1,101))
    assert Counter(r["topic"] for r in reviews) == recipe["topic_counts"]
    assert sum(len(r["messages"]) == 5 for r in reviews) == 25
    assert manifest["comparisons"] == 20
    assert manifest["lyrics_downloaded"] == manifest["full_requested_samples"] == 0
    assert lf["passed"] and lf["files"] == manifest["body_files"]
    clusters = {}
    for version, cluster in build["snapshot"]["clusters"].items():
        clusters.setdefault(cluster, set()).add(splits[version])
    assert all(len(values) == 1 for values in clusters.values())
    for r in reviews:
        assert r["lyrics_status"] == "pending_source_text"
        assert not r["training_ready_for_requested_behavior"]
        assert r["messages"][0] == {"role":"system","content":recipe["system_prompt"]}
        assert r["token_count"] <= config.generation.max_tokens
        assert all(splits[evidence[e]["version_id"]] == r["split"] for e in r["fact_evidence_ids"])
        assert all(splits[evidence[e]["version_id"]] == "train" for e in r["shared_style_evidence_ids"])
        assert r["review"]["accepted"] and not r["review"]["reasons"]
        assert min(r["review"][k] for k in ("grounding","naturalness","character_fit","context_fit")) >= 4
        if r["old_version"]:
            assert [m["content"] for m in r["messages"] if m["role"]=="user"] == [
                m["content"] for m in r["old_version"]["messages"] if m["role"]=="user"]
        for m in r["messages"]:
            if m["role"]=="assistant":
                assert len(m["content"]) <= recipe["max_reply_chars"]
                assert "♪" not in m["content"] and "待补" not in m["content"]
    for split in ("train","validation","test"):
        file = root / "body_only" / (split+".jsonl")
        assert digest(file.read_bytes()) == manifest["body_files"][file.name]
        assert len(file.read_text().splitlines()) == manifest["splits"][split] == lf["splits"][split]["count"]
    original = Path(config.workspace).parent / "corpus.sqlite"
    prep = json.loads((Path(config.workspace)/"preparation.json").read_text())
    assert digest(original.read_bytes()) == prep["original_database_sha256"]
    report = {k:manifest[k] for k in ("build_id","body_count","full_requested_samples","lyrics_downloaded",
                                     "topic_counts","splits","multi_turn","assistant_replies","reply_chars","comparisons")}
    report.update(passed=True, original_database_unchanged=True,
                  checks=["100_unique_slots","topic_quotas","comparison_prompts","shared_style_train_only",
                          "fact_source_split","cluster_isolation","no_lyric_placeholder","actual_lf_load","file_hashes"])
    (root/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    store.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--recipe",required=True)
    args=parser.parse_args()
    audit(args.config,args.recipe)
