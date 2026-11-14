"""Pinned acquisition and conservative import of fictional-character evidence."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import httpx
import yaml
from pydantic import Field, model_serializer, model_validator

from ..models import StrictModel, digest
from .character import eligible_for_character, voice_dossier
from .contracts import (
    BehaviorPack,
    CanonEvidence,
    CharacterPack,
    EvidenceItem,
    InteractionFragment,
    PersonaEntry,
    PersonaSpec,
    Transform,
)
from .ingest import SourcePackage, ingest
from .store import file_hash, write_json
from .story import extract_prts, parse_story


class CharacterSource(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    format: Literal["arknights_script", "wiki", "prts_story", "text"]
    url: str | None = None
    path: str | None = None
    revision: str | None = None
    sha256: str | None = None
    scene_id: str
    group_id: str
    chapter: int | None = Field(default=None, ge=0)
    event_time: str | None = None
    known_at_chapter: int | None = Field(default=None, ge=0)
    published_at: str | None = None
    optional: bool = False

    @model_validator(mode="after")
    def location(self):
        if bool(self.url) == bool(self.path):
            raise ValueError("Source needs exactly one URL or local path")
        if self.url and "raw.githubusercontent.com" in self.url and not re.search(r"/[0-9a-f]{40}/", self.url):
            raise ValueError("GitHub raw sources must be pinned to a commit")
        return self


class SourceSelection(StrictModel):
    """Explicit, exact-source assertions; no LLM-generated fact is auto-promoted."""
    source_id: str
    quote: str = Field(min_length=1)
    occurrence: int = Field(default=0, ge=0)
    statement: str = Field(min_length=1)
    kind: Literal["fact", "experience", "expression", "reaction"]
    speaker: str | None = None
    knowledge_status: Literal["experienced", "explicitly_known", "reported", "inferred", "unknown"]
    known_from_quote: str = Field(min_length=1)
    known_at_chapter: int = Field(ge=0)
    event_time: str = Field(min_length=1)
    access_reason: str = Field(min_length=1)
    fact_topic: str | None = None

    @model_serializer(mode="wrap")
    def compatible_dump(self, handler):
        result = handler(self)
        if self.fact_topic is None:
            result.pop("fact_topic", None)
        return result


class CharacterPreparation(StrictModel):
    schema_version: Literal["character-preparation/1"] = "character-preparation/1"
    character: CharacterPack
    sources: list[CharacterSource] = Field(min_length=1)
    selections: list[SourceSelection] = Field(default_factory=list)
    seed: int = 42
    split_weights: dict[str, int] = Field(default_factory=lambda: {"train": 75, "validation": 15, "test": 10})
    split_overrides: dict[str, Literal["train", "validation", "test"]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def sources_unique(self):
        if len({s.id for s in self.sources}) != len(self.sources):
            raise ValueError("Source IDs must be unique")
        if set(self.split_weights) != {"train", "validation", "test"} or any(v < 1 for v in self.split_weights.values()):
            raise ValueError("Positive train/validation/test source weights required")
        if set(s.source_id for s in self.selections) - {s.id for s in self.sources}:
            raise ValueError("Selection refers to missing source")
        return self


def split_for(group, config):
    if group in config.split_overrides:
        return config.split_overrides[group]
    number = int(digest([config.seed, group])[:12], 16) % sum(config.split_weights.values())
    for split, weight in config.split_weights.items():
        if number < weight:
            return split
        number -= weight
    raise AssertionError("Invalid split allocation")


def capture(source, directory, base, client):
    receipt_path = directory / (source.id + ".json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt["source"] != source.model_dump(mode="json"):
            raise ValueError("Source configuration changed; use a new workspace")
        for key in ("raw", "text"):
            if file_hash(directory / receipt[key + "_file"]) != receipt[key + "_sha256"]:
                raise ValueError("Source snapshot changed")
        return (directory / receipt["text_file"]).read_text(encoding="utf-8"), receipt
    if source.path:
        raw = (base / source.path).read_bytes()
    else:
        response = client.get(source.url)
        response.raise_for_status()
        raw = response.content
    if source.sha256 and digest(raw) != source.sha256:
        raise ValueError("Source checksum mismatch: " + source.id)
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    revision = source.revision
    if source.format in {"wiki", "prts_story"}:
        text, page_revision = extract_prts(text, story=source.format == "prts_story")
        if source.revision and page_revision != source.revision:
            raise ValueError("MediaWiki revision mismatch")
        revision = page_revision or revision
    if not text.strip():
        raise ValueError("Empty source body")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (source.id + ".raw")).write_bytes(raw)
    (directory / (source.id + ".txt")).write_bytes(text.encode())
    receipt = {"source": source.model_dump(mode="json"), "raw_file": source.id + ".raw",
               "text_file": source.id + ".txt", "raw_sha256": digest(raw),
               "text_sha256": digest(text), "revision": revision}
    write_json(receipt_path, receipt)
    return text, receipt


def prepare_character(store, config_path, *, client=None):
    path = Path(config_path).resolve()
    config = CharacterPreparation.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    pack = config.character
    existing = store.objects("character")
    if existing and any(c["id"] != pack.id for c in existing):
        raise ValueError("Use a separate workspace for each CharacterPack version")
    if store.objects("evidence") and not existing:
        raise ValueError("Do not add a character to an existing legacy workspace")
    store.put("character", pack.id, pack)
    store.put("character_preparation", pack.id, config)
    # This immutable partition is created before extracting profiles or calling teachers.
    split_manifest = {s.group_id: split_for(s.group_id, config) for s in config.sources}
    store.put("character_splits", pack.id, split_manifest)
    write_json(store.root / "source-splits.json", split_manifest)
    owns_client = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "PersonaLoom/1"})
    coverage, seen = [], {}
    pending_selections = list(config.selections)
    try:
        for source in config.sources:
            row = {"source_id": source.id, "scene_id": source.scene_id, "chapter": source.chapter,
                   "split": split_manifest[source.group_id], "evidence": 0, "interactions": 0}
            try:
                text, receipt = capture(source, store.root / "sources", path.parent, client)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                row.update(status="unavailable" if source.optional else "blocked", issues=[str(exc)])
                coverage.append(row)
                continue
            store.put("character_source", source.id, receipt)
            row.update(source_sha256=receipt["text_sha256"], revision=receipt["revision"])
            parsed = parse_story(text) if source.format in {"arknights_script", "prts_story"} else None
            if parsed:
                write_json(store.root / "parsed" / (source.id + ".json"), parsed)
                row.update(branches=len(parsed["paths"]), parser_revision=parsed["parser_revision"])
                if parsed["issues"]:
                    row.update(status="needs_review", issues=parsed["issues"])
                    coverage.append(row)
                    continue
            # Detect exact mirrored scenes across URLs, ignoring rendering commands.
            signature = digest(sorted({(line["speaker"], line["text"]) for branch in parsed["paths"]
                                       for line in branch["lines"]}, key=str)) if parsed else digest(text)
            if signature in seen:
                previous = seen[signature]
                if previous["split"] != row["split"]:
                    raise ValueError("Mirrored source crosses frozen splits: " + source.id)
                row.update(status="duplicate", duplicate_of=previous["source_id"])
                coverage.append(row)
                continue
            seen[signature] = row
            evidence, interactions, seen_lines = [], [], set()
            version = pack.id + ":" + source.id + ":" + digest(text)[:16]
            lineage = [Transform(operation="original", parent_ids=[version], actor="source-import")]
            if parsed:
                for branch in parsed["paths"]:
                    for index, line in enumerate(branch["lines"]):
                        # Preserve every NPC and narrator in parsed.json, never attribute them to the target.
                        if line["speaker"] not in [pack.name, *pack.aliases] or len(line["text"]) < 6:
                            continue
                        before = branch["lines"][max(0, index - 3):index]
                        after = branch["lines"][index + 1:index + 3]
                        key = (line["line"], tuple(x["line"] for x in before), tuple(x["line"] for x in after))
                        if key in seen_lines:
                            continue
                        seen_lines.add(key)
                        previous = before[-1] if before else None
                        question = previous["text"] if previous and previous["speaker"] not in (
                            None, pack.name, *pack.aliases) else None
                        identity = digest([pack.id, version, key])
                        canon = CanonEvidence(character_id=pack.character_id, scene_id=source.scene_id,
                            branch_id=branch["id"], chapter=source.chapter, event_time=source.event_time,
                            known_at_chapter=source.known_at_chapter, knowledge_status="experienced",
                            known_from=[f"{source.id}:L{line['line']}"],
                            access_reason="原作明确标注的本人发言；仅证明在此语境中的表达，不自动证明话语内容为世界事实。",
                            source_line=line["line"])
                        item = EvidenceItem(id=identity, document_id=source.group_id, version_id=version,
                            source_sha256=digest(text), url=source.url or ("local:" + source.id),
                            source_type=source.format, source_ids=[source.id], quote=line["text"],
                            meaning="本人在原作情境中的发言：" + line["text"], language=pack.language,
                            speaker=line["speaker"], attribution="character_dialogue",
                            start=line["start"], end=line["end"],
                            context_before="\n".join((x["speaker"] or "旁白") + "：" + x["text"] for x in before),
                            context_after="\n".join((x["speaker"] or "旁白") + "：" + x["text"] for x in after),
                            preceding_question=question, published_at=source.published_at,
                            time_locator=f"{source.scene_id} / {branch['id']} / L{line['line']}",
                            uses=["expression", "reaction"], status="eligible", canon=canon,
                            limitations=["仅学习表达和反应；不能把台词中的假设、猜测、梦境或他人经历直接变成本人事实。",
                                         "上下文中的其他说话人和旁白不属于本人的口吻。"],
                            group_ids=[source.group_id], split=row["split"], lineage=lineage)
                        if not eligible_for_character(item.model_dump(mode="json"), pack, use="expression"):
                            item.status = "needs_review"
                        evidence.append(item)
                        if item.status == "eligible":
                            interactions.append(InteractionFragment(id="interaction-" + identity, evidence_id=identity,
                                question=question, reply=item.quote, before=item.context_before, after=item.context_after,
                                speaker=item.speaker, occasion=source.scene_id, locator=item.time_locator,
                                question_origin="recovered_exact" if question else "missing", lineage=lineage))
            for selection in [s for s in pending_selections if s.source_id == source.id]:
                starts = [m.start() for m in re.finditer(re.escape(selection.quote), text)]
                if selection.occurrence >= len(starts) or selection.known_from_quote not in text:
                    raise ValueError("Selection/knowledge-access quote absent: " + source.id)
                start = starts[selection.occurrence]
                source_line = text.count("\n", 0, start) + 1
                speaker = selection.speaker
                if parsed:
                    matches = [line for branch in parsed["paths"] for line in branch["lines"]
                               if line["start"] <= start and start + len(selection.quote) <= line["end"]]
                    if not matches or any(line["speaker"] != speaker for line in matches):
                        raise ValueError("Selection speaker differs from raw story")
                canon = CanonEvidence(character_id=pack.character_id, scene_id=source.scene_id, branch_id="selected",
                    chapter=source.chapter, known_at_chapter=selection.known_at_chapter,
                    event_time=selection.event_time, knowledge_status=selection.knowledge_status,
                    known_from=[f"{source.id}:quote:{digest(selection.known_from_quote)}"],
                    access_reason=selection.access_reason, source_line=source_line)
                uses = ["fact"] if selection.kind in {"fact", "experience"} else [selection.kind]
                identity = digest([pack.id, version, selection.model_dump()])
                item = EvidenceItem(id=identity, document_id=source.group_id, version_id=version,
                    source_sha256=digest(text), url=source.url or ("local:" + source.id), source_type=source.format,
                    source_ids=[source.id], quote=selection.quote, meaning=selection.statement, language=pack.language,
                    speaker=speaker, attribution="character_dialogue" if speaker in [pack.name, *pack.aliases]
                    else "editor_description" if source.format == "wiki" else "other_speaker",
                    start=start, end=start + len(selection.quote), published_at=source.published_at,
                    time_locator=f"{source.scene_id} / L{source_line}", uses=uses, status="eligible", canon=canon,
                    fact_topic=selection.fact_topic,
                    limitations=[selection.access_reason, "不得扩展为没有证据的共同记忆或其他事件。"],
                    group_ids=[source.group_id], split=row["split"], lineage=lineage)
                if not eligible_for_character(item.model_dump(mode="json"), pack, use=uses[0]):
                    item.status = "needs_review"
                evidence.append(item)
                pending_selections.remove(selection)
            package = SourcePackage(version_id=version, document_id=source.group_id, text=text,
                source_path=str(store.root / "sources" / (source.id + ".txt")), source_sha256=digest(text),
                evidence=evidence, interactions=interactions)
            package_path = store.root / "packages" / (source.id + ".json")
            write_json(package_path, package)
            counts = ingest(store, package_path)
            row.update(counts, status="imported" if evidence else "reference_only")
            coverage.append(row)
    finally:
        if owns_client:
            client.close()
    behavior = BehaviorPack(id=pack.behavior_id, character_id=pack.id, identity=pack.name,
        self_reference=None, lyric_policy="optional", song_library_sha256=None,
        public_experience_each_turn=False, min_traits_each_turn=0, distinctive_trait_each_turn=False,
        language=pack.language, notes=pack.expression_rules + pack.boundaries)
    store.put("behavior", behavior.id, behavior)
    # Training profile cannot leak validation or heldout source text.
    evidence = [e for e in store.objects("evidence") if eligible_for_character(e, pack)]
    entries = [PersonaEntry(id="profile-" + e["id"], kind="fact" if "fact" in e["uses"] else "expression",
        statement=e["meaning"], situation=e["canon"]["scene_id"], evidence_ids=[e["id"]],
        limitations="；".join(e["limitations"])) for e in evidence if e["split"] == "train"]
    persona = PersonaSpec(id=pack.persona_id, name=pack.name, language=pack.language, entries=entries,
        unknown_boundaries=pack.boundaries, evidence_snapshot=digest([e for e in evidence if e["split"] == "train"]))
    report = {"character_id": pack.id, "character_sha256": pack.fingerprint, "sources": coverage,
              "source_counts": dict(Counter(s["status"] for s in coverage)),
              "eligible_by_split": dict(Counter(e["split"] for e in evidence)),
              "facts_by_split": dict(Counter(e["split"] for e in evidence if "fact" in e["uses"])),
              "pending_selections": [s.model_dump() for s in pending_selections],
              "ready": not pending_selections and not any(s["status"] == "blocked" for s in coverage),
              "scope": "Source coverage is not evidence of model quality; unresolved sources are quarantined."}
    # Don't freeze an incomplete profile: failed acquisition can be resumed safely.
    if report["ready"]:
        voice = voice_dossier(store, pack)
        if voice:
            store.put("character_voice", pack.id, {"character_sha256": pack.fingerprint, "facets": voice})
            write_json(store.root / "voice-dossier.json", voice)
            report["voice_facets"] = len(voice)
            report["voice_anchor_count"] = len({e["id"] for v in voice for e in v["anchors"]})
        store.put("persona", persona.id, persona)
        write_json(store.root / "persona.json", persona)
    write_json(store.root / "character.json", pack)
    write_json(store.root / "behavior.json", behavior)
    write_json(store.root / "coverage.json", report)
    return report
