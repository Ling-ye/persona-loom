"""Audit exact user-supplied lyric endings, split isolation, and actual training-loader results."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from persona_data.lyric_revision import apply_prompt_overrides
from persona_data.models import digest, load_config
from persona_data.store import Store


def audit(config_path):
    config = load_config(config_path)
    store = Store(config.workspace)
    try:
        result = store.db.execute(
            "SELECT id FROM builds WHERE character=? AND status='awaiting_human_review' ORDER BY updated_at DESC",
            (config.character.id,)).fetchone()
        assert result, "No completed lyric pilot"
        build = store.build(result["id"])
        root = Path(config.workspace) / "reviews" / build["id"]
        manifest = json.loads((root / "manifest.json").read_text())
        rows = json.loads((root / "review.json").read_text())
        provenance = json.loads((root / "provenance.json").read_text())
        library = provenance["lyric_library"]
        original = json.loads(Path(build["snapshot"]["recipe"]["body_review"]).read_text())
        original = apply_prompt_overrides(original, build["snapshot"]["recipe"].get("replace_user_prompts", {}))
        originals = {r["number"]: r for r in original}
        lf = json.loads((root / "dataset/llamafactory_validation.json").read_text())
        assert lf["passed"] and lf["files"] == manifest["files"]
        assert len(rows) == manifest["samples"] == 100
        assert {r["number"] for r in rows} == set(range(1, 101))
        assert sum(len(r["messages"]) == 5 for r in rows) == 25
        base = build["snapshot"]["base_snapshot"]
        evidence = {e["id"]: e for e in store.evidence_for(config.character.id, base["versions"])}
        selected = {d["id"] for d in store.selected_documents(config)}
        assert set(base["versions"]) | set(library["splits"]) <= selected
        usage, shared = Counter(), defaultdict(set)
        for line in library["lines"]:
            shared[line["text_key"]].add(line["split"])
        assert all(len(splits) == 1 for splits in shared.values())
        cluster_splits = defaultdict(set)
        for version, cluster in library["clusters"].items():
            cluster_splits[cluster].add(library["splits"][version])
        assert all(len(values) == 1 for values in cluster_splits.values())
        for song in library["songs"]:
            raw = Path(config.workspace) / song["raw_path"]
            assert digest(raw.read_bytes()) == song["original_sha256"]
        for row in rows:
            assert row["messages"][0]["content"] == build["snapshot"]["recipe"]["system_prompt"]
            assert row["split"] == originals[row["number"]]["split"]
            assert [m for m in row["messages"] if m["role"] == "user"] == [
                m for m in originals[row["number"]]["messages"] if m["role"] == "user"]
            assert all(base["splits"][evidence[e]["version_id"]] == row["split"] for e in row["fact_evidence_ids"])
            assert all(base["splits"][evidence[e]["version_id"]] == "train" for e in row["shared_style_evidence_ids"])
            replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
            assert len(replies) == len(row["lyrics"])
            for reply, ref in zip(replies, row["lyrics"]):
                assert reply.count("\n♪ ") == 1 and reply.endswith("\n♪ " + ref["text"])
                assert library["splits"][ref["version_id"]] == row["split"]
                version = store.db.execute("SELECT payload FROM versions WHERE id=?", (ref["version_id"],)).fetchone()
                text = json.loads(version["payload"])["text"]
                assert text[ref["start"]:ref["end"]] == ref["text"]
                assert text.splitlines()[ref["line_number"] - 1].strip() == ref["text"]
                usage[ref["text_key"]] += 1
            assert row["review"]["accepted"] and not row["review"]["reasons"]
            assert min(row["review"][key] for key in ("grounding","naturalness","character_fit","context_fit")) >= 4
            assert row["token_count"] <= config.generation.max_tokens
        assert sum(usage.values()) == manifest["lyric_endings"] == 125
        assert max(usage.values()) <= 5
        assert Counter(r["topic"] for r in rows) == Counter(r["topic"] for r in original)
        for split, count in (("train",80),("validation",10),("test",10)):
            path = root / "dataset" / (split + ".jsonl")
            assert digest(path.read_bytes()) == manifest["files"][path.name]
            assert len(path.read_text().splitlines()) == count == lf["splits"][split]["count"]
        prep = json.loads((Path(config.workspace)/"preparation.json").read_text())
        assert digest(Path(prep["prior_database"]).read_bytes()) == prep["prior_database_sha256"]
        assert digest(Path(build["snapshot"]["recipe"]["body_review"]).read_bytes()) == prep["body_review_sha256"]
        report = {"passed": True, "build_id": build["id"], "samples":100, "lyric_endings":125,
                  "songs_imported":len(library["songs"]), "unique_lyric_lines":len(usage),
                  "max_line_uses":max(usage.values()), "original_database_unchanged":True,
                  "actual_llamafactory_load":True, "max_tokens":max(v["max_tokens"] for v in lf["splits"].values()),
                  "checks":["exact_raw_substrings","125_final_lyrics","song_split_isolation",
                            "fact_and_style_lineage","disabled_source_check","hashes","actual_lf_load"]}
        (root/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    audit(parser.parse_args().config)
