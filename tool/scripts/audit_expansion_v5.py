"""Audit the bounded 200-sample deliverable against its immutable approved source."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from persona_data.lyric_expand import ExpansionCandidate, duplicate_errors, read_expansion_recipe
from persona_data.models import digest, load_config
from persona_data.quality import atomic_json
from persona_data.store import Store

root = Path(__file__).resolve().parents[1]
config = load_config(root / "configs/isekaijoucho-v5.yaml")
recipe = read_expansion_recipe(root / "configs/isekaijoucho-expand-v5.yaml")
workspace = Path(config.workspace)
store = Store(workspace)
try:
    builds = [r[0] for r in store.db.execute("SELECT id FROM builds WHERE character=? ORDER BY created_at DESC", (config.character.id,))]
    build = next(store.build(b) for b in builds if store.build(b)["snapshot"].get("pipeline") == "lyric-expansion-v5")
    build_id, snapshot = build["id"], build["snapshot"]
    rows = sorted(store.samples(build_id), key=lambda r: r["candidate"]["number"])
    assert len(rows) == 200
    assert [r["candidate"]["number"] for r in rows] == list(range(1, 201))
    approved = {r["candidate"]["number"]: r for r in store.samples(recipe["approved_build"])}
    assert all(r["candidate"] == approved[r["candidate"]["number"]]["candidate"]
               and r["split"] == approved[r["candidate"]["number"]]["split"] for r in rows[:100])
    assert Counter(r["split"] for r in rows) == {"train": 160, "validation": 20, "test": 20}
    assert sum(len(r["candidate"]["messages"]) == 5 for r in rows) == 50

    library = json.loads((workspace / "lyrics/library.json").read_text())
    lines = {line["id"]: line for line in library["lines"]}
    docs = {r["id"]: r for r in store.selected_documents(config)}
    for song in library["songs"]:
        assert digest((workspace / song["raw_path"]).read_bytes()) == song["original_sha256"]
    facts = {e["id"]: e for e in store.evidence_for(config.character.id, snapshot["base_snapshot"]["versions"])}
    fact_splits = snapshot["base_snapshot"]["splits"]
    cluster_splits = defaultdict(set)
    for version, cluster in snapshot["base_snapshot"]["clusters"].items():
        cluster_splits[cluster].add(fact_splits[version])
    assert all(len(splits) == 1 for splits in cluster_splits.values())
    usage, song_splits, lyric_text_splits = Counter(), defaultdict(set), defaultdict(set)
    endings = 0
    for row in rows:
        c = row["candidate"]
        assert c["messages"][0] == {"role": "system", "content": recipe["system_prompt"]}
        answers = [m["content"] for m in c["messages"] if m["role"] == "assistant"]
        assert len(answers) == len(c["lyrics"]) == len(c["replies"])
        for answer, ref, reply in zip(answers, c["lyrics"], c["replies"]):
            source = lines[ref["id"]]
            assert ref["split"] == source["split"] == row["split"]
            assert all(ref[k] == source[k] for k in source)
            assert answer == reply["body"].strip() + "\n♪ " + source["text"]
            assert answer.count("\n♪ ") == 1
            original = docs[ref["version_id"]]["document"]["text"]
            assert original[ref["start"]:ref["end"]] == ref["text"]
            assert original.splitlines()[ref["line_number"] - 1].strip() == ref["text"]
            assert len(reply["body"]) <= 120
            usage[ref["text_key"]] += 1
            song_splits[ref["version_id"]].add(row["split"])
            lyric_text_splits[ref["text_key"]].add(row["split"])
            endings += 1
        assert all(fact_splits[facts[eid]["version_id"]] == row["split"] for eid in c["fact_evidence_ids"])
        assert all(fact_splits[facts[eid]["version_id"]] == "train" for eid in c["shared_style_evidence_ids"])
        assert 0 < row["token_count"] <= 2048
        assert not row["review"]["reasons"]
        assert min(row["review"][key] for key in ("grounding", "naturalness", "character_fit", "context_fit")) >= 4
    assert endings == 250
    assert max(usage.values()) <= 5
    assert all(len(splits) == 1 for splits in list(song_splits.values()) + list(lyric_text_splits.values()))
    heldout = [m["content"] for line in Path(recipe["evaluation_prompts"]).read_text().splitlines()
               for m in json.loads(line)["messages"] if m["role"] == "user"]
    for row in rows[100:]:
        c = row["candidate"]
        candidate = ExpansionCandidate.model_validate({k: c[k] for k in ExpansionCandidate.model_fields})
        others = [r for r in rows if r["id"] != row["id"]]
        assert not duplicate_errors(candidate, others, heldout), c["number"]

    output = workspace / "reviews" / build_id
    for split in ("train", "validation", "test"):
        actual = [json.loads(line)["messages"] for line in (output / "dataset" / (split + ".jsonl")).read_text().splitlines()]
        assert actual == [r["candidate"]["messages"] for r in rows if r["split"] == split]
    validation = json.loads((output / "dataset/llamafactory_validation.json").read_text())
    assert validation["passed"]
    assert validation["files"] == {p.name: digest(p.read_bytes()) for p in (output / "dataset").glob("*.jsonl")}
    prep = json.loads((workspace / "preparation.json").read_text())
    assert digest(Path(prep["prior_database"]).read_bytes()) == prep["prior_database_sha256"]
    prior_review = Path(prep["prior_database"]).parent / "reviews" / recipe["approved_build"] / "review.json"
    assert digest(prior_review.read_bytes()) == prep["prior_review_sha256"]
    report = {"build_id": build_id, "passed": True, "samples": 200, "approved_100_unchanged": True,
              "additional": 100, "splits": {"train": 160, "validation": 20, "test": 20}, "multi_turn": 50,
              "lyric_endings": endings, "unique_lyric_lines": len(usage), "max_line_uses": max(usage.values()),
              "songs_used": len(song_splits), "all_lyrics_match_original_files": True,
              "whole_song_and_fact_source_splits_preserved": True, "shared_style_training_sources_only": True,
              "heldout_50_excluded_from_addition": True, "exact_and_near_duplicate_checks_passed": True,
              "actual_llamafactory_load": True, "prior_database_unchanged": True,
              "weights_trained": False}
    atomic_json(output / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
finally:
    store.close()
