"""Canonical dataset records and shared, framework-independent export/validation."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field

from .models import AdapterError, StrictModel, digest, now
from .persona_policy import PersonaAnnotation, persona_errors, review_errors
from .quality import as_messages, atomic_json
from .recipe import Recipe
from .singing import behavior_report, quota, singing_errors, training_material


class DatasetMessage(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class DatasetRecord(StrictModel):
    schema_version: Literal[2] = 2
    sample_id: str
    split: Literal["train", "validation", "test"]
    origin: Literal["observed", "translated", "rewritten", "synthetic"] = "synthetic"
    topic: str
    scenario: str = ""
    messages: list[DatasetMessage]
    fact_evidence_ids: list[str] = Field(default_factory=list)
    style_evidence_ids: list[str] = Field(default_factory=list)
    resources: list[dict] = Field(default_factory=list)
    review: dict = Field(default_factory=dict)
    token_count: int | None = None
    source_language: str | None = None
    output_language: str | None = None
    legacy_references: dict[str, list[str]] = Field(default_factory=dict)
    persona_annotations: list[PersonaAnnotation] = Field(default_factory=list)
    singing_task: dict = Field(default_factory=dict)


def normalize_record(row, build, character, evidence):
    candidate = row["candidate"]
    messages = candidate["messages"]
    if not messages or messages[0]["role"] != "system":
        messages = as_messages(candidate, character.name, build.get("profile") or {})
    legacy_ids = candidate.get("evidence_ids", [])
    facts = candidate.get(
        "fact_evidence_ids", [eid for eid in legacy_ids if evidence.get(eid, {}).get("kind") == "facts"]
    )
    styles = candidate.get(
        "style_evidence_ids",
        candidate.get(
            "shared_style_evidence_ids",
            [eid for eid in legacy_ids if evidence.get(eid, {}).get("kind") == "style"],
        ),
    )
    legacy_references = {}
    # Older lyric candidates called all locally cited excerpts "facts", including style excerpts.
    # Keep their original declarations explicitly while normalizing by the stored evidence kind.
    if candidate.get("schema_version") != 2 and any(
        evidence.get(eid, {}).get("kind") != "facts" for eid in facts
    ):
        legacy_references = {"fact_evidence_ids": facts, "style_evidence_ids": styles}
        styles = sorted(set(styles) | {eid for eid in facts if evidence.get(eid, {}).get("kind") == "style"})
        facts = [eid for eid in facts if evidence.get(eid, {}).get("kind") == "facts"]
    return DatasetRecord(
        sample_id=row["id"],
        split=row["split"],
        origin=candidate.get("origin", "synthetic"),
        topic=candidate.get("topic", candidate.get("category", "daily")),
        scenario=candidate.get("scenario", ""),
        messages=messages,
        fact_evidence_ids=facts,
        style_evidence_ids=styles,
        legacy_references=legacy_references,
        source_language=candidate.get("source_language"),
        output_language=candidate.get("output_language"),
        resources=candidate.get("resources", candidate.get("lyrics", [])),
        review=row["review"],
        token_count=row["token_count"] or None,
        persona_annotations=candidate.get("persona_annotations", []),
        singing_task=candidate.get("singing_task", {}),
    ).model_dump()


def validate_record(record):
    record = DatasetRecord.model_validate(record).model_dump()
    messages = record["messages"]
    if not messages or messages[0]["role"] != "system":
        raise ValueError("Require one system message")
    dialogue = messages[1:]
    if not dialogue or len(dialogue) % 2:
        raise ValueError("Require complete dialogue turns")
    if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(dialogue)):
        raise ValueError("Invalid role order")
    if any(not m["content"].strip() for m in messages):
        raise ValueError("Empty message")
    if any(
        token in m["content"]
        for m in messages
        for token in ("<think>", "</think>", "<|im_start|>", "<|im_end|>")
    ):
        raise ValueError("Training control tokens in message")
    return record


def validate_export(directory, character_id=None, build_id=None):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    required = {"train.jsonl", "validation.jsonl", "test.jsonl", "dataset_info.json", "provenance.json"}
    if manifest.get("schema_version") != 2 or not required <= manifest.get("files", {}).keys():
        raise ValueError("Unsupported or incomplete export manifest")
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("schema_version") != 2 or provenance.get("build_id") != manifest["build_id"]:
        raise ValueError("Export build identity mismatch")
    for name, sha in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path.read_bytes()) != sha:
            raise ValueError(f"Export checksum mismatch: {name}")
    snapshot = provenance["snapshot"]
    owner = snapshot.get("character", snapshot.get("base_snapshot", {}).get("character", {}))
    if character_id and (not isinstance(owner, dict) or owner.get("id") != character_id):
        raise ValueError("Build does not belong to selected character")
    if build_id and manifest["build_id"] != build_id:
        raise ValueError("Export build identity mismatch")
    records = [validate_record(row) for row in provenance["samples"]]
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Duplicate sample IDs")
    counts = {}
    for split in ("train", "validation", "test"):
        rows = [
            json.loads(line) for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        expected = [{"messages": r["messages"]} for r in records if r["split"] == split]
        if rows != expected:
            raise ValueError(f"Export and provenance differ: {split}")
        counts[split] = len(rows)
    if counts != manifest["counts"]:
        raise ValueError("Manifest counts differ")
    evidence = {e["id"]: e for e in provenance["evidence"]}
    snapshot = provenance["snapshot"]
    base = snapshot.get("base_snapshot", snapshot)
    fact_splits = base.get("splits", {})
    profile_ids = set(
        snapshot.get("profile_evidence_ids", (provenance.get("profile") or {}).get("evidence_ids", []))
    )
    enhanced = snapshot.get("policy_version") == "persona-singing-v1"
    recipe = Recipe.model_validate(snapshot["recipe"]) if enhanced else Recipe()
    markers = (provenance.get("profile") or {}).get("persona_markers", [])
    lyric_bank = {line["id"]: line for line in (snapshot.get("lyric_library") or {}).get("lines", [])}
    training_rows = [{"split": r["split"], "candidate": r} for r in records]
    seen, seen_pairs = training_material(training_rows)
    for record in records:
        for field, kind in (("fact_evidence_ids", "facts"), ("style_evidence_ids", "style")):
            for eid in record[field]:
                item = evidence.get(eid)
                if not item or item["kind"] != kind:
                    raise ValueError("Missing or wrong-kind evidence")
                allowed_split = "train" if kind == "style" and eid in profile_ids else record["split"]
                if fact_splits.get(item["version_id"]) != allowed_split:
                    raise ValueError("Cross-split evidence")
        for resource in record["resources"]:
            shared = (enhanced and recipe.lyrics.split_policy == "shared"
                      and resource.get("kind") == "lyrics" and resource.get("scope") == "shared"
                      and resource.get("id") in lyric_bank
                      and resource.get("version_id") in snapshot.get("lyric_versions", []))
            if not shared and resource.get("split") != record["split"]:
                raise ValueError("Cross-split resource")
            suffix = snapshot.get("recipe", {}).get("lyrics", {}).get("suffix", "\n♪ ")
            index = resource.get("message_index")
            if index is not None:
                if (
                    not isinstance(index, int)
                    or not 0 <= index < len(record["messages"])
                    or record["messages"][index]["role"] != "assistant"
                    or not record["messages"][index]["content"].endswith(suffix + resource["text"])
                ):
                    raise ValueError("Resource text differs from dialogue")
        if enhanced:
            body = [dict(m) for m in record["messages"][1:]]
            for resource in record["resources"]:
                if resource.get("kind") == "lyrics":
                    index = resource["message_index"] - 1
                    suffix = recipe.lyrics.suffix + resource["text"]
                    if 0 <= index < len(body) and body[index]["content"].endswith(suffix):
                        body[index]["content"] = body[index]["content"][:-len(suffix)]
            errors = persona_errors(body, record["persona_annotations"], markers, recipe.persona,
                                    record["style_evidence_ids"])
            errors += singing_errors(record["messages"], record["resources"], record["singing_task"],
                                     lyric_bank, recipe.lyrics, record["split"])
            errors += review_errors(record["review"], len(body) // 2, recipe.persona.enabled)
            if recipe.persona.enabled and (
                not record["review"].get("accepted")
                or min(record["review"].get(k, 0) for k in ("grounding", "naturalness", "style")) < 4
                or record["review"].get("reasons")
            ):
                errors.append("persona_review_not_accepted")
            if record["split"] != "train" and recipe.lyrics.split_policy == "shared":
                if (any(r["id"] not in seen for r in record["resources"])
                        or any((p["prompt_line"]["id"], p["answer_line_id"]) not in seen_pairs
                               for p in record["singing_task"].get("continuations", []))):
                    errors.append("unseen_evaluation_lyric")
            if errors:
                raise ValueError(f"Persona/singing policy failed: {record['sample_id']}: {sorted(set(errors))}")
    report = behavior_report(records, recipe, markers) if enhanced else None
    if enhanced:
        if recipe.lyrics.enabled and any(v > recipe.lyrics.max_line_uses
                                         for v in report["lyric_text_uses"].values()):
            raise ValueError("Lyric line usage exceeds recipe")
        if manifest["status"] == "completed":
            if sum(counts.values()) != recipe.target:
                raise ValueError("Completed export target mismatch")
            if recipe.lyrics.require_all_songs_in_train and (
                set(report["training_song_uses"]) != set(snapshot["lyric_versions"])
            ):
                raise ValueError("Missing training song coverage")
            if any(recipe.lyrics.task_weights.get(k, 0) for k in ("request_song", "continue_song")):
                for split, count in counts.items():
                    expected = {k: v for k, v in quota(recipe.lyrics.task_weights, count).items() if v}
                    if report["tasks_by_split"][split] != expected:
                        raise ValueError("Singing task quota mismatch")
                    actual_topics = dict(Counter(r["topic"] for r in records if r["split"] == split))
                    if actual_topics != {k: v for k, v in quota(recipe.topics, count).items() if v}:
                        raise ValueError("Topic quota mismatch")
    return {
        "passed": True,
        "behavior": report,
        "counts": counts,
        "review_type": "automatic_data_checks",
        "human_verified": False,
        "legacy_reference_notes": [
            {
                "sample_id": r["sample_id"],
                "reason": "legacy_evidence_kind_normalized",
                "original": r["legacy_references"],
            }
            for r in records
            if r["legacy_references"]
        ],
        "files": manifest["files"],
    }


def export_dataset(config, store, build_id):
    build = store.build(build_id)
    if not build or build["character"] != config.character.id:
        raise AdapterError("not_found", "Build does not belong to selected character")
    snapshot = build["snapshot"]
    if snapshot.get("sources") != [s.model_dump() for s in config.selected()]:
        raise AdapterError(
            "source_selection_changed", "Enabled sources changed; build a new dataset snapshot"
        )
    rows = store.samples(build_id)
    # Resolve immutable evidence IDs through each build, never through current extraction jobs.
    ids = set(snapshot.get("evidence_ids", snapshot.get("base_snapshot", {}).get("evidence_ids", [])))
    for row in rows:
        c = row["candidate"]
        for field in ("evidence_ids", "fact_evidence_ids", "style_evidence_ids", "shared_style_evidence_ids"):
            ids.update(c.get(field, []))
    ids.update((build["profile"] or {}).get("evidence_ids", []))
    evidence = {
        r["id"]: json.loads(r["payload"])
        for r in store.db.execute("SELECT id,payload FROM evidence WHERE character=?", (config.character.id,))
        if r["id"] in ids
    }
    if ids - evidence.keys():
        raise AdapterError("missing_evidence", "Build refers to missing evidence")
    records = [validate_record(normalize_record(row, build, config.character, evidence)) for row in rows]
    versions = {
        r["id"]: json.loads(r["payload"])
        for r in store.db.execute(
            "SELECT v.id,v.payload FROM versions v JOIN documents d ON d.id=v.document_id WHERE d.character=?",
            (config.character.id,),
        )
    }
    for item in evidence.values():
        doc = versions.get(item["version_id"])
        if not doc or item["quote"] not in doc["text"]:
            raise AdapterError("invalid_evidence", "Evidence does not match the original document")
        if item.get("offset") is not None and doc["text"][item["offset"] : item["end"]] != item["quote"]:
            raise AdapterError("invalid_evidence", "Evidence offsets do not match the original document")
    for record in records:
        source_lines = list(record["resources"]) + [
            p["prompt_line"] for p in record["singing_task"].get("continuations", [])
        ]
        for resource in source_lines:
            doc = versions.get(resource.get("version_id"))
            if not doc or resource.get("text") not in doc["text"]:
                raise AdapterError("invalid_resource", "Resource text does not match the original document")
            if (
                resource.get("start") is not None
                and doc["text"][resource["start"] : resource["end"]] != resource["text"]
            ):
                raise AdapterError("invalid_resource", "Resource offsets differ")
    root = Path(config.workspace) / "exports" / build_id
    root.mkdir(parents=True, exist_ok=True)
    counts, registry = {}, {}
    for split in ("train", "validation", "test"):
        subset = [r for r in records if r["split"] == split]
        counts[split] = len(subset)
        path = root / f"{split}.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in subset),
            encoding="utf-8",
        )
        temporary.replace(path)
        if subset:
            registry["persona_" + split] = {
                "file_name": path.name,
                "formatting": "sharegpt",
                "columns": {"messages": "messages"},
                "tags": {
                    "role_tag": "role",
                    "content_tag": "content",
                    "user_tag": "user",
                    "assistant_tag": "assistant",
                    "system_tag": "system",
                },
            }
    atomic_json(root / "dataset_info.json", registry)
    atomic_json(
        root / "provenance.json",
        {
            "schema_version": 2,
            "build_id": build_id,
            "snapshot": snapshot,
            "user_defined_persona": {
                "origin": "user_defined",
                "self_reference": snapshot.get("recipe", {}).get("persona", {}).get("self_reference"),
                "enabled": snapshot.get("recipe", {}).get("persona", {}).get("enabled", False),
            },
            "profile": build["profile"],
            "samples": records,
            "evidence": sorted(evidence.values(), key=lambda e: e["id"]),
        },
    )
    enhanced = snapshot.get("policy_version") == "persona-singing-v1"
    additional = []
    coverage = dict(snapshot.get("coverage", {}))
    if enhanced:
        recipe = Recipe.model_validate(snapshot["recipe"])
        markers = (build["profile"] or {}).get("persona_markers", [])
        report = behavior_report(records, recipe, markers)
        coverage["behavior"] = report
        atomic_json(root / "behavior_report.json", report)
        additional.append("behavior_report.json")
        if records:
            (root / "inference_system.txt").write_text(records[0]["messages"][0]["content"] + "\n",
                                                     encoding="utf-8")
            additional.append("inference_system.txt")
        evaluations = [
            {"id": r["sample_id"], "messages": r["messages"][:2],
             "followup_user_messages": [m for m in r["messages"][3:] if m["role"] == "user"],
             "checks": {"self_reference": recipe.persona.self_reference,
                        "min_extra_markers": recipe.persona.min_extra_markers_per_reply,
                        "lyric_required": recipe.lyrics.enabled,
                        "singing_task": r["singing_task"]}}
            for r in records if r["split"] == "test"
        ]
        (root / "evaluation_prompts.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in evaluations), encoding="utf-8")
        additional.append("evaluation_prompts.jsonl")
        cards = []
        for r in records:
            msgs = "".join("<p><b>" + html.escape(m["role"]) + "</b><br>"
                           + html.escape(m["content"]).replace("\n", "<br>") + "</p>"
                           for m in r["messages"][1:])
            refs = html.escape(json.dumps(
                {"persona": r["persona_annotations"], "lyrics": r["resources"],
                 "review": r["review"]}, ensure_ascii=False, indent=2))
            cards.append("<article><h2>" + html.escape(r["split"] + " · " + r["sample_id"])
                         + "</h2>" + msgs + "<details><summary>来源与审核</summary><pre>"
                         + refs + "</pre></details></article>")
        (root / "review.html").write_text(
            '<!doctype html><html lang="zh"><meta charset="utf-8"><title>角色与唱词审核</title>'
            '<style>body{max-width:1000px;margin:32px auto;font-family:system-ui;padding:0 20px}'
            'article{border-bottom:1px solid #ddd;padding:20px 0}pre{white-space:pre-wrap}</style>'
            '<h1>角色与唱词数据集</h1><p>合成对话 · 自动审核 · 共享歌词曲目</p>'
            + "".join(cards) + "</html>", encoding="utf-8")
        additional.append("review.html")
    atomic_json(root / "coverage.json", coverage)
    files = {
        name: digest((root / name).read_bytes())
        for name in (
            "train.jsonl",
            "validation.jsonl",
            "test.jsonl",
            "dataset_info.json",
            "provenance.json",
            "coverage.json",
            *additional,
        )
    }
    framework_report = root / "llamafactory_validation.json"
    if framework_report.exists():
        previous = json.loads(framework_report.read_text(encoding="utf-8"))
        current = {name: sha for name, sha in files.items() if name.endswith(".jsonl")}
        if previous.get("files") != current:
            atomic_json(framework_report, {"passed": False, "status": "export_changed", "files": current})
    gaps = snapshot.get("gaps", [])
    atomic_json(
        root / "manifest.json",
        {
            "schema_version": 2,
            "build_id": build_id,
            "counts": counts,
            "status": build["status"],
            "target": build["target"],
            "files": files,
            "gaps": gaps,
            "origins": dict(Counter(r["origin"] for r in records)),
            "human_verified": False,
            "review_type": "machine",
            "tokenizer_checked": bool(records) and all(r["token_count"] for r in records),
            "exported_at": now(),
        },
    )
    report = validate_export(root)
    atomic_json(root / "validation.json", report)
    return root
