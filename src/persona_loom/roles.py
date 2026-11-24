"""Apply optional character-specific constraints at the teacher boundary."""

import json

from .contracts import project_root


def apply_pack(spec, character, behavior):
    import yaml

    from persona_data.loom.contracts import CharacterPack

    profiles = json.loads((project_root() / "presets/roles.json").read_text())
    profile = next((p for p in profiles if p["id"] == spec.role_id), {})
    if not profile.get("pack"):
        return character, behavior
    preset = CharacterPack.model_validate(
        yaml.safe_load((project_root() / profile["pack"]).read_text())["character"]
    )
    fields = ("required_reply_terms", "conversation_strategy", "address_consistency")
    updates = {k: getattr(preset, k) for k in fields}
    if spec.use_role_pack:
        updates.update(
            voice_facets=preset.voice_facets,
            character_id=preset.character_id,
            canon_cutoff_chapter=preset.canon_cutoff_chapter,
            delivery_strategy=preset.delivery_strategy,
        )
    updates.update(
        expression_rules=list(dict.fromkeys([*preset.expression_rules, *character.expression_rules])),
        boundaries=list(dict.fromkeys([*preset.boundaries, *character.boundaries])),
    )
    return character.model_copy(update=updates), behavior


def collect_pack(root, spec):
    """Import audited evidence and verify its original text spans using the native source-package reader."""
    from collections import Counter, defaultdict
    from pathlib import Path
    from shutil import copyfile

    from persona_data.loom.ingest import ingest
    from persona_data.loom.store import Store, file_hash, read_rows, write_json
    from persona_data.models import digest

    from .catalog import load_json

    if (root / "research.json").exists():
        return load_json(root / "research.json")
    factory = next(p for p in load_json(project_root() / "presets/roles.json") if p["id"] == spec.role_id)
    pointer = project_root() / factory["source_registry"]
    if not pointer.is_file():
        raise ValueError(f"本机缺少冻结角色资料包登记 {pointer}。可以提供自己的参考文件生成新库。")
    registry = load_json(pointer)
    release = Path(registry["delivery_output"]) / "release"
    ready = Path(registry["ready_receipt"])
    if (
        file_hash(ready) != registry["ready_receipt_sha256"]
        or file_hash(release / "manifest.json") != load_json(ready)["artifacts"]["release"]
    ):
        raise ValueError("角色资料包与正式审核回执不同。")
    manifest = load_json(release / "manifest.json")
    for n in ("evidence.jsonl", "character.json", "source-splits.json", "character-sources.jsonl"):
        if file_hash(release / n) != manifest["files"][n]:
            raise ValueError(f"角色资料包文件发生变化 {n}")
    character = load_json(release / "character.json")
    if character["canon_cutoff"] != spec.canon_cutoff:
        raise ValueError("剧情截止点与所选冻结角色包不同。请改用匹配的资料。")
    evidence = read_rows(release / "evidence.jsonl")
    by_version = defaultdict(list)
    for e in evidence:
        by_version[e["version_id"]].append(e)
    sources = Path(registry["workspace"]) / "sources"
    packages = sources.parent / "packages"
    partitions = load_json(release / "source-splits.json")
    evidence = []
    docs = []
    with Store(root / "corpus") as corpus:
        for item in read_rows(release / "character-sources.jsonl"):
            ident = item["source"]["id"]
            path = packages / (ident + ".json")
            if not path.is_file():
                continue
            binding = load_json(path)
            partition = partitions.get(item["source"]["group_id"])
            rows = {
                e["id"]: e
                for e in binding["evidence"]
                if e["status"] == "eligible" and e["split"] == partition
            }
            rows.update({e["id"]: e for e in by_version.pop(binding["version_id"], [])})
            rows = list(rows.values())
            if item["source"]["url"] in spec.excluded_sources:
                continue
            if not rows:
                continue
            for row in rows:
                if row["split"] != partition or (
                    "expression" in row["uses"]
                    and row["status"] == "eligible"
                    and (
                        row["speaker"] not in [character["name"], *character["aliases"]]
                        or row["attribution"] != "character_dialogue"
                    )
                ):
                    raise ValueError(f"冻结资料包的分区或说话人不符 {row['id']}")
            evidence.extend(rows)
            raw, text = sources / item["raw_file"], sources / item["text_file"]
            if file_hash(raw) != item["raw_sha256"] or file_hash(text) != item["text_sha256"]:
                raise ValueError(f"角色原文指纹不符 {ident}")
            dest = root / "sources" / (ident + ".txt")
            dest.parent.mkdir(exist_ok=True)
            copyfile(text, dest)
            copyfile(raw, dest.with_suffix(".raw"))
            source_text = dest.read_text()
            package = root / "evidence" / (ident + ".json")
            write_json(
                package,
                {
                    "version_id": binding["version_id"],
                    "document_id": binding["document_id"],
                    "text": source_text,
                    "source_path": str(dest),
                    "source_sha256": digest(source_text),
                    "evidence": rows,
                    "interactions": [],
                },
            )
            ingest(corpus, package)
            docs.append(
                {
                    "id": ident,
                    "evidence_version": binding["version_id"],
                    "title": item["source"]["scene_id"],
                    "url": item["source"]["url"],
                    "group": item["source"]["group_id"],
                    "text_file": str(dest.relative_to(root)),
                    "text_sha256": item["text_sha256"],
                }
            )
    if by_version:
        raise ValueError("部分已审核证据缺少原文版本。")
    coverage = {
        s: dict(
            Counter(
                kind for e in evidence if e["split"] == s and e["status"] == "eligible" for kind in e["uses"]
            )
        )
        for s in ("train", "validation", "test")
    }
    gaps = [s + " 缺少 " + k for s, v in coverage.items() for k in ("fact", "expression") if not v.get(k)]
    write_json(root / "source-splits.json", partitions)
    report = {
        "character": character,
        "documents": docs,
        "evidence": evidence,
        "coverage": coverage,
        "gaps": gaps,
        "ready": not gaps,
        "failures": [],
        "conflicts": [],
        "source_pack": registry["delivery_version"],
        "source_receipt_sha256": file_hash(ready),
    }
    write_json(root / "research.json", report)
    return report
