"""Canonical dataset records and shared, framework-independent export/validation."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field

from .experience import ExperienceAnnotation, ExperienceCard, annotation_errors, verify_cards
from .models import AdapterError, StrictModel, digest, now
from .persona_policy import PersonaAnnotation, persona_errors, review_errors
from .quality import as_messages, atomic_json
from .recipe import Recipe
from .role_behavior import behavior_metrics
from .role_review import paired_reviews, review_report
from .singing import behavior_report, quota, singing_errors, topic_quotas, training_material
from .system_prompts import minimal_system_plan


class DatasetMessage(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class DatasetRecord(StrictModel):
    schema_version: Literal[2] = 2
    sample_id: str
    slot_id: str = ""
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
    inherited_from: dict = Field(default_factory=dict)
    roleplay_metadata: dict = Field(default_factory=dict)
    experience_annotations: list[ExperienceAnnotation] = Field(default_factory=list)
    experience_mode: str = "none"
    planned_experience_ids: list[str] = Field(default_factory=list)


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
        slot_id=candidate.get("slot_id", ""),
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
        inherited_from=candidate.get("inherited_from", {}),
        roleplay_metadata=candidate.get("roleplay_metadata", {}),
        experience_annotations=candidate.get("experience_annotations", []),
        experience_mode=candidate.get("experience_mode", "none"),
        planned_experience_ids=candidate.get("planned_experience_ids", []),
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
    if any(not m["content"].strip() for m in dialogue):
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
    if provenance["snapshot"].get("extension"):
        for split in counts:
            path = root / ("additional_" + split + ".jsonl")
            if path.name not in manifest["files"]:
                raise ValueError("Missing increment export")
            actual = [json.loads(line) for line in path.read_text().splitlines()]
            expected = [{"messages": r["messages"]} for r in records
                        if r["split"] == split and not r.get("inherited_from")]
            if actual != expected:
                raise ValueError("Increment export differs from merged data")
    evidence = {e["id"]: e for e in provenance["evidence"]}
    snapshot = provenance["snapshot"]
    base = snapshot if snapshot.get("extension") else snapshot.get("base_snapshot", snapshot)
    fact_splits = base.get("splits", {})
    profile_ids = set(
        snapshot.get("profile_evidence_ids", (provenance.get("profile") or {}).get("evidence_ids", []))
    )
    enhanced = snapshot.get("policy_version") == "persona-singing-v1"
    recipe = Recipe.model_validate(snapshot["recipe"]) if enhanced else Recipe()
    markers = (provenance.get("profile") or {}).get("persona_markers", [])
    lyric_bank = {line["id"]: line for line in (snapshot.get("lyric_library") or
                                             snapshot.get("base_snapshot", {}).get("lyric_library") or {}).get("lines", [])}
    training_rows = [{"split": r["split"], "candidate": r} for r in records]
    seen, seen_pairs = training_material(training_rows)
    main_recipe = recipe
    experience_cards = {c["experience_id"]: c for c in snapshot.get("experience_cards", [])}
    if recipe.experience.enabled:
        source_data = snapshot["experience_sources"]
        for split in counts:
            local_cards = [c for c in experience_cards.values() if c["split"] == split]
            allowed = {eid for eid, e in source_data["evidence"].items()
                       if fact_splits.get(e["version_id"]) == split}
            checked = verify_cards([{k: c[k] for k in ExperienceCard.model_fields} for c in local_cards],
                                   source_data | {"allowed_training_evidence_ids": sorted(allowed)}, owner["id"])
            if any(c["source_witnesses"] != experience_cards[c["experience_id"]]["source_witnesses"] for c in checked):
                raise ValueError("Experience source witnesses changed")
    experience_plan = {s["slot_id"]: s for s in snapshot.get("experience_plan", [])}
    systems = {}
    if recipe.system_prompt.mode == "mixed_minimal":
        systems = minimal_system_plan(snapshot.get("system_prompt_slots", snapshot.get("experience_plan", [])), recipe.system_prompt,
                                      snapshot["generation"]["seed"], snapshot.get("system_prompt_policy_version"))
        if not systems or systems != snapshot.get("system_prompt_plan"):
            raise ValueError("System prompt plan changed")
    for record in records:
        inherited = record.get("inherited_from")
        recipe = (Recipe.model_validate(snapshot["base_snapshot"]["recipe"])
                  if inherited and snapshot.get("extension") else main_recipe)
        record_markers = (snapshot["base_profile"].get("persona_markers", [])
                          if inherited and snapshot.get("extension") else markers)
        record_snapshot = snapshot["base_snapshot"] if inherited else snapshot
        if recipe.system_prompt.mode == "mixed_minimal":
            expected_system = systems.get(record["slot_id"])
            if not expected_system or record["messages"][0] != {"role": "system", "content": expected_system["content"]}:
                raise ValueError("System differs from the frozen system plan")
        elif not record["messages"][0]["content"].strip():
            raise ValueError("Full system mode requires a nonempty system")
        if inherited and (not snapshot.get("extension")
                          or inherited.get("build_id") != snapshot["extension"]["base_build_id"]
                          or inherited.get("sample_id") not in snapshot["extension"]["base_records"]):
            raise ValueError("Invalid inherited sample lineage")
        if inherited:
            expected = snapshot["extension"]["base_records"][inherited["sample_id"]]
            if digest([record["split"], record["messages"]]) != expected:
                raise ValueError("Inherited base dialogue changed")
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
                      and resource.get("version_id") in record_snapshot.get("lyric_versions", []))
            if not shared and resource.get("split") != record["split"]:
                raise ValueError("Cross-split resource")
            suffix = record_snapshot.get("recipe", {}).get("lyrics", {}).get("suffix", "\n♪ ")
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
            if recipe.persona.intensity == "strong" and not inherited and record["roleplay_metadata"] != {
                "reaction_origin": "simulated_context", "training_amplification": "strong"
            }:
                raise ValueError("Missing simulated/amplified expression annotation")
            body = [dict(m) for m in record["messages"][1:]]
            for resource in record["resources"]:
                if resource.get("kind") == "lyrics":
                    index = resource["message_index"] - 1
                    suffix = recipe.lyrics.suffix + resource["text"]
                    if 0 <= index < len(body) and body[index]["content"].endswith(suffix):
                        body[index]["content"] = body[index]["content"][:-len(suffix)]
            errors = persona_errors(body, record["persona_annotations"], record_markers, recipe.persona,
                                    record["style_evidence_ids"])
            errors += singing_errors(record["messages"], record["resources"], record["singing_task"],
                                     lyric_bank, recipe.lyrics, record["split"])
            errors += review_errors(record["review"], len(body) // 2, recipe.persona.enabled, recipe.persona.intensity,
                                    recipe.persona.self_reference_mode, recipe.persona.identity_mode)
            if recipe.experience.enabled and not inherited:
                # Resolve the canonical plan from the immutable snapshot, not declarations in a sample.
                slot = experience_plan.get(record["slot_id"])
                if not slot or slot["turns"] != len(body) // 2:
                    raise ValueError("Missing experience slot plan")
                if slot["split"] != record["split"]:
                    raise ValueError("Cross-split experience slot")
                if slot.get("identity_probe_users") and [m["content"] for m in body if m["role"] == "user"] != slot["identity_probe_users"]:
                    raise ValueError("Identity probe questions changed")
                if slot.get("unknown_fact_probe_user") and body[-2]["content"] != slot["unknown_fact_probe_user"]:
                    raise ValueError("Unknown-information probe question changed")
                if any(cid not in experience_cards or experience_cards[cid]["split"] != record["split"]
                       for cid in slot["experience_ids"]):
                    raise ValueError("Cross-split or missing experience card")
                if (record["experience_mode"] != slot["experience_mode"]
                        or record["planned_experience_ids"] != slot["experience_ids"]):
                    raise ValueError("Experience plan differs from exported sample")
                errors += annotation_errors(record["experience_annotations"], slot, experience_cards,
                                            record["fact_evidence_ids"])
                pair = record["review"].get("role_review", {})
                checked_pair = paired_reviews({axis: {"result": {"reviews": [pair.get(axis, {})]}}
                                               for axis in ("facts", "expression")}, [slot],
                                              persona=recipe.persona)[slot["slot_id"]]
                if not checked_pair["accepted"] or not record["review"].get("accepted"):
                    errors.append("dual_role_review_failed")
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
    recipe = main_recipe
    report = behavior_report(records, recipe, markers) if enhanced else None
    if enhanced:
        if recipe.persona.identity_mode == "immersive":
            metrics = behavior_metrics(records, recipe, snapshot["lyric_library"] or {})
            report.update(metrics)
            if metrics["behavior_passed"] != metrics["assistant_turns"]:
                raise ValueError("Immersive behavior coverage is incomplete")
        if recipe.lyrics.enabled and any(v > recipe.lyrics.max_line_uses
                                         for v in report["lyric_text_uses"].values()):
            raise ValueError("Lyric line usage exceeds recipe")
        if manifest["status"] == "completed":
            if sum(counts.values()) != manifest["target"]:
                raise ValueError("Completed export target mismatch")
            if recipe.lyrics.require_all_songs_in_train and (
                set(report["training_song_uses"]) != set(snapshot["lyric_versions"])
            ):
                raise ValueError("Missing training song coverage")
            groups = [(recipe, [r for r in records if not r.get("inherited_from")])]
            if snapshot.get("extension"):
                inherited_rows = [r for r in records if r.get("inherited_from")]
                if len(inherited_rows) != snapshot["extension"]["base_samples"]:
                    raise ValueError("Inherited sample count mismatch")
                if len({r["inherited_from"]["sample_id"] for r in inherited_rows}) != len(inherited_rows):
                    raise ValueError("Duplicate inherited sample lineage")
                groups.append((Recipe.model_validate(snapshot["base_snapshot"]["recipe"]), inherited_rows))
            for group_recipe, group in groups:
                if len(group) != group_recipe.target:
                    raise ValueError("Increment/base target mismatch")
                group_counts = {s: sum(r["split"] == s for r in group) for s in counts}
                n = group_recipe.target
                val = max(1, int(n * .1)) if n >= 3 else 0
                if group_counts != {"train": n - 2 * val, "validation": val, "test": val}:
                    raise ValueError("Increment/base split quota mismatch")
                expected_topics = topic_quotas(group_recipe, group_counts)
                if any(group_recipe.lyrics.task_weights.get(k, 0) for k in ("request_song", "continue_song")):
                    for split, count in group_counts.items():
                        expected = {k: v for k, v in quota(group_recipe.lyrics.task_weights, count).items() if v}
                        tasks = dict(Counter(r["singing_task"]["type"] for r in group if r["split"] == split))
                        if tasks != expected:
                            raise ValueError("Singing task quota mismatch")
                        actual_topics = dict(Counter(r["topic"] for r in group if r["split"] == split))
                        if actual_topics != {k: v for k, v in expected_topics[split].items() if v}:
                            raise ValueError("Topic quota mismatch")
                if group_recipe.persona.intensity == "strong":
                    expected_turns = quota({str(t): 1 for t in group_recipe.turns}, len(group))
                    actual_turns = Counter(str((len(r["messages"]) - 1) // 2) for r in group)
                    if dict(actual_turns) != expected_turns:
                        raise ValueError("Strong persona turn quota mismatch")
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
        if recipe.persona.identity_mode == "immersive":
            report.update(behavior_metrics(records, recipe, snapshot["lyric_library"] or {}))
        if snapshot.get("extension"):
            delta = [r for r in records if not r.get("inherited_from")]
            report["additional"] = behavior_report(delta, recipe, markers)
            report["additional"]["samples"] = len(delta)
            report["additional"]["topics"] = dict(Counter(r["topic"] for r in delta))
            report["additional"]["turn_counts"] = dict(Counter(str((len(r["messages"]) - 1) // 2) for r in delta))
            for split in ("train", "validation", "test"):
                name = "additional_" + split + ".jsonl"
                (root / name).write_text("".join(
                    json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n"
                    for r in delta if r["split"] == split), encoding="utf-8")
                additional.append(name)
                registry["persona_additional_" + split] = dict(registry["persona_" + split], file_name=name)
            atomic_json(root / "dataset_info.json", registry)
        coverage["behavior"] = report
        atomic_json(root / "behavior_report.json", report)
        additional.append("behavior_report.json")
        if recipe.experience.enabled:
            pairs = [r["review"]["role_review"] for r in records if not r.get("inherited_from")]
            role_report = review_report(pairs)
            role_report["experiences"] = {
                "cards": len(snapshot.get("experience_cards", [])),
                "categories": dict(Counter(c["category"] for c in snapshot.get("experience_cards", []))),
                "dialogue_modes": dict(Counter(r["experience_mode"] for r in records if not r.get("inherited_from"))),
                "annotated_turns": sum(len(r["experience_annotations"]) for r in records if not r.get("inherited_from")),
                "evaluation_scope": "independent source groups; simulated conversation settings",
            }
            attempts = [r["review"]["role_review"] for r in store.samples(build_id, accepted=False)
                        if r["review"].get("role_review")]
            role_report["screening_attempts"] = review_report(attempts)
            role_report["screening_attempts"]["note"] = "Stored candidate attempts, including rejections; not a model benchmark."
            atomic_json(root / "role_review_report.json", role_report)
            additional.append("role_review_report.json")
        if records:
            inference_system = (recipe.system_prompt.short_prompt if recipe.system_prompt.mode == "mixed_minimal"
                                else next((r for r in records if not r.get("inherited_from")), records[0])["messages"][0]["content"])
            (root / "inference_system.txt").write_text(inference_system + "\n",
                                                     encoding="utf-8")
            additional.append("inference_system.txt")
        evaluations = [
            {"id": r["sample_id"], "messages": r["messages"][:2],
             "followup_user_messages": [m for m in r["messages"][3:] if m["role"] == "user"],
             "checks": {"self_reference": recipe.persona.self_reference,
                        "identity_mode": recipe.persona.identity_mode,
                        "experience_mode": r["experience_mode"],
                        "review_axes": ["facts", "expression"] if recipe.experience.enabled else [],
                        "min_extra_markers": (snapshot.get("base_snapshot", {}).get("recipe", {}).get("persona", {})
                                               .get("min_extra_markers_per_reply", 1) if r.get("inherited_from")
                                               else recipe.persona.min_extra_markers_per_reply),
                        "lyric_required": recipe.lyrics.enabled,
                        "singing_task": r["singing_task"]}}
            for r in records if r["split"] == "test" and (not recipe.experience.enabled or not r.get("inherited_from"))
        ]
        (root / "evaluation_prompts.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in evaluations), encoding="utf-8")
        additional.append("evaluation_prompts.jsonl")
        cards = []
        for index, r in enumerate(records, 1):
            msgs = "".join("<p><b>" + html.escape(m["role"]) + "</b><br>"
                           + html.escape(m["content"]).replace("\n", "<br>") + "</p>"
                           for m in r["messages"][1:])
            trace = {"persona": r["persona_annotations"], "lyrics": r["resources"], "review": r["review"]}
            if recipe.experience.enabled:
                ids = {cid for a in r["experience_annotations"] for cid in a["experience_ids"]}
                trace.update(experience_annotations=r["experience_annotations"],
                             experiences=[c for c in snapshot["experience_cards"] if c["experience_id"] in ids],
                             fact_evidence=[evidence[eid] for eid in r["fact_evidence_ids"]],
                             style_evidence=[evidence[eid] for eid in r["style_evidence_ids"]])
            refs = html.escape(json.dumps(trace, ensure_ascii=False, indent=2))
            number = f"{index:02d} · " if recipe.persona.identity_mode == "immersive" else ""
            cards.append("<article><h2>" + html.escape(number + r["split"] + " · " + r["sample_id"])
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
