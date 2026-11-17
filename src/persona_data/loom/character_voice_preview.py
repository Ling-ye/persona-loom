"""Controlled voice revision previews. These never admit samples to training."""
from pathlib import Path

import yaml
from pydantic import Field

from ..models import AdapterError, StrictModel, digest
from .character import character_for, required_reply_errors, voice_dossier
from .contracts import AgentContext, BehaviorPack, PersonaSpec, ScenarioPlan
from .generation import generate_dialogue, review_dialogue, style_references
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


class VoiceProbe(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    opening: str = Field(min_length=1)
    user_goal: str = Field(min_length=1)
    emotional_cues: str = ""
    development: list[str] = Field(default_factory=list)
    ending: str = Field(min_length=1)
    turns: int = Field(default=3, ge=2, le=6)


def preview_plans(store, character_id, baseline, teacher_identity, limit=12, probes=None, *,
                  probes_only=False, parents=None):
    """Reuse only real first user turns; later users may depend on the old answer."""
    if not 1 <= limit <= 12:
        raise ValueError("Voice preview is limited to the first twelve examples")
    baseline = Path(baseline)
    if verify_bundle(baseline).get("kind") != "character_samples_v1" and not parents:
        raise ValueError("Expected a sealed character sample bundle")
    character = character_for(store, character_id=character_id)
    if not voice_dossier(store, character):
        raise ValueError("Voice preview requires a source-backed voice profile")
    source_file = baseline / "samples.jsonl"
    all_originals = read_rows(source_file) if source_file.exists() else read_rows(baseline / "records.jsonl")
    originals = [] if probes_only or parents else all_originals[:limit]
    extra = [VoiceProbe.model_validate(p) for p in yaml.safe_load(Path(probes).read_text(encoding="utf-8"))] if probes else []
    if len(extra) > 4 or len({p.id for p in extra}) != len(extra):
        raise ValueError("At most four distinct supplemental voice probes are allowed")
    # Supplemental probes are fresh train scenarios. Reusing even a nonselected
    # validation opening would silently cross the frozen scenario partition.
    known_openings = {row["messages"][0]["content"] for row in all_originals}
    from .character_production import near_duplicate
    if any(near_duplicate(probe.opening, opening) for probe in extra for opening in known_openings):
        raise ValueError("Supplemental probes must use new openings; extensions must inherit their parent split and evidence")
    evidence = store.objects("evidence")
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    engine = {name: file_hash(Path(__file__).with_name(name)) for name in (
        "character_voice_preview.py", "character.py", "character_prompts.py", "generation.py", "contracts.py",
        "teacher.py", "prompt_packing.py")}
    binding = {"purpose": "voice_calibration_only", "character_id": character.id,
               "character_sha256": character.fingerprint, "teacher": teacher_identity, "engine": engine,
               "baseline_manifest_sha256": file_hash(baseline / "manifest.json"),
               "student_system_mode": "empty", "training_accepted": False, "human_review_pending": True}
    if extra:
        binding["supplemental_probes"] = [p.model_dump() for p in extra]
    extensions = yaml.safe_load(Path(parents).read_text(encoding="utf-8")) if parents else []
    if extensions:
        if verify_bundle(baseline).get("kind") not in {"character_voice_preview_v1", "character_refinement_preview_v1"}:
            raise ValueError("Extensions require a sealed full-record character preview")
        if len(extensions) > 12 or len({p["record_id"] for p in extensions}) != len(extensions):
            raise ValueError("At most twelve distinct parents may be extended")
        binding["parent_extensions"] = extensions
    if probes_only:
        binding["probes_only"] = True
    if character.required_reply_terms:
        binding["required_reply_terms"] = character.required_reply_terms
    fingerprint = digest(binding)
    store.put("voice_preview_binding", fingerprint, binding)
    plans = []
    for index, row in enumerate(originals):
        if row["messages"][0]["role"] != "user" or row["messages"][1]["role"] != "assistant":
            raise ValueError("Baseline must start from a real user turn with no system or assistant priming")
        selected = []
        for source in row["evidence"]:
            if source.get("canon", {}).get("character_id") != character.character_id:
                raise ValueError("Baseline belongs to a different character")
            # New pack IDs are expected; exact source spans, purposes and frozen split must agree.
            matches = [e for e in evidence if all(e[k] == source[k] for k in (
                "source_ids", "quote", "start", "end", "split", "uses"))]
            if not matches:
                raise ValueError("Baseline source no longer matches: " + source["id"])
            selected.append(min(matches, key=lambda e: e["id"]))
        plan = ScenarioPlan(id=f"voice-preview-{index + 1:02d}", split=row["split"], category=row["category"],
            family="相同开场的表达修订", user_goal="回应这条实际用户发言。", opening=row["messages"][0]["content"],
            user_background="", emotional_cues="", development=[], ending="", turns=1, context=AgentContext(),
            evidence_ids=list(dict.fromkeys(e["id"] for e in selected)),
            group_ids=sorted({g for e in selected for g in e["group_ids"]}), behavior_id=behavior.id,
            behavior_sha256=behavior.fingerprint, song_ids=[], run_fingerprint=fingerprint,
            input_policy="no_identity_v1", student_system_mode="empty", character_id=character.id)
        plans.append((plan, row))
    if extensions:
        parent_records = {r["id"]: r for r in read_rows(baseline / "records.jsonl")}
        supplied = {e["id"]: e for e in read_rows(baseline / "evidence.jsonl")} if (baseline / "evidence.jsonl").exists() else {}
        current = {e["id"]: e for e in evidence}
        for item in extensions:
            parent = parent_records[item["record_id"]]
            if digest(parent) != item["record_sha256"]:
                raise ValueError("Parent record hash changed")
            selected = []
            for key in parent["plan"]["evidence_ids"]:
                source = supplied.get(key) or current.get(key)
                if not source:
                    raise ValueError("Parent evidence unavailable; import its verified source package")
                if source.get("canon", {}).get("character_id") != character.character_id:
                    raise ValueError("Parent belongs to another character")
                matches = [e for e in evidence if all(e[k] == source[k] for k in (
                    "source_ids", "quote", "start", "end", "split", "uses"))]
                if not matches or source["split"] != parent["plan"]["split"]:
                    raise ValueError("Parent evidence crosses or changed its partition")
                selected.append(min(matches, key=lambda e: e["id"]))
            raw = {**parent["plan"], "id": "voice-extension-" + digest(item)[:16],
                   "turns": item["turns"], "development": item["development"],
                   "opening": parent["messages"][0]["content"], "character_id": character.id,
                   "behavior_id": behavior.id, "behavior_sha256": behavior.fingerprint,
                   "evidence_ids": [e["id"] for e in selected], "run_fingerprint": fingerprint}
            if not 2 <= item["turns"] <= 12:
                raise ValueError("Extensions require 2–12 complete regenerated turns")
            if set(parent["plan"]["group_ids"]) - {g for e in selected for g in e["group_ids"]}:
                # Keep all original scenario/source group lineage, including family groups.
                raw["group_ids"] = parent["plan"]["group_ids"]
            plans.append((ScenarioPlan.model_validate(raw), None))
    from .character import eligible_for_character
    from .input_policy import plan_errors
    for probe in extra:
        facts = [e for e in evidence if e["split"] == "train" and eligible_for_character(e, character, use="fact")]
        plan = ScenarioPlan(id="voice-probe-" + probe.id, split="train", category="reaction", family="人物反应短对话",
            **probe.model_dump(exclude={"id"}), user_background="", context=AgentContext(),
            evidence_ids=[e["id"] for e in facts], group_ids=sorted({g for e in facts for g in e["group_ids"]}),
            behavior_id=behavior.id, behavior_sha256=behavior.fingerprint, song_ids=[], run_fingerprint=fingerprint,
            input_policy="no_identity_v1", student_system_mode="empty", character_id=character.id)
        errors = plan_errors({"input_policy": "no_identity_v1", "student_system_mode": "empty",
                              "identity_aliases": [character.name, *character.aliases]}, plan)
        if errors:
            raise ValueError("Voice probe leaks role instructions: " + str(errors))
        plans.append((plan, None))
    return binding, plans


def preview_one(store, teacher, plan):
    character = character_for(store, character_id=plan.character_id)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    feedback = []
    for attempt in range(3 if plan.turns == 1 else 1):
        record = generate_dialogue(store, teacher, plan, persona, attempt,
                                   voice_feedback=feedback if attempt else None)
        for retry in range(3):
            try:
                reviewed = review_dialogue(store, teacher, record)
                break
            except AdapterError as exc:
                if not exc.retryable or retry == 2:
                    raise
        review = reviewed.reviews[-1]
        receipt = {"record_id": reviewed.id, "attempt": attempt, "automatic_review_passed": review.accepted,
                   "training_accepted": False, "review": review.model_dump()}
        store.put("voice_preview_attempt", reviewed.id, receipt)
        if review.accepted:
            break
        feedback.append({"attempt": attempt, "rejected_reply": record.messages[-1].content,
                         "reasons": review.reasons,
                         "voice_assessment": store.get("turn_review", record.id)["voice_assessment"]})
    # Even a positive automatic style review cannot unlock production generation.
    store.put("voice_preview", reviewed.id, reviewed)
    return reviewed


def write_preview(store, binding, plans, records, output):
    character = character_for(store, character_id=binding["character_id"])
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    by_id = {record.plan.id: record for record in records}
    if set(by_id) != {p.id for p, _ in plans}:
        raise ValueError("Incomplete voice preview")
    pairs, dialogues, mapping = [], [], []
    for plan, original in plans:
        record = by_id[plan.id]
        if record.plan != plan or (original is not None and len(record.messages) != 2):
            raise ValueError("Preview must compare one reply to the identical first user message")
        errors = required_reply_errors(character, [m.content for m in record.messages if m.role == "assistant"])
        if errors:
            raise ValueError("Preview violates required reply terms: " + record.id + " / " + ", ".join(errors))
        refs = style_references(store, plan, behavior)
        if original is not None:
            raw_a, raw_b = original["messages"][1]["content"], record.messages[1].content
            masked = []
            for text in (raw_a, raw_b):
                for marker in (character.name, *character.aliases, character.default_interlocutor):
                    text = text.replace(marker, "")
                masked.append(text)
            pairs.append({"id": plan.id, "prompt": plan.opening, "history": [record.messages[0].model_dump()],
                          "A": masked[0], "B": masked[1], "raw_A": raw_a, "raw_B": raw_b,
                          "evidence": list(refs.values()),
                          "winner": None, "reason": ""})
            if character.required_reply_terms:
                pairs[-1].update(A=raw_a, B=raw_b, masked_A=masked[0], masked_B=masked[1])
        review = store.get("turn_review", record.id)
        dialogues.append({"id": plan.id, "messages": [m.model_dump() for m in record.messages],
                          "category": plan.category, "split": plan.split, "turns": plan.turns,
                          "evidence": list(refs.values()), "turn_review": review,
                          "accepted": None, "reason": ""})
        mapping.append({"id": plan.id, "old_record_id": original["id"] if original else None, "new_record_id": record.id,
                        "record_sha256": digest(record.model_dump(mode="json")), "A": "previous", "B": "revised",
                        "automatic_review_passed": record.reviews[-1].accepted,
                        "voice_assessment": review["voice_assessment"], "training_accepted": False,
                        "attempts": [a for a in store.objects("voice_preview_attempt")
                                     if a["record_id"].startswith(plan.id + ":run:" + plan.run_fingerprint[:16] + ":")]})
    with artifact_stage(output) as stage:
        write_rows(stage / "pairs.jsonl", pairs)
        write_rows(stage / "records.jsonl", records)
        write_rows(stage / "evidence.jsonl", [store.get("evidence", key)
            for key in sorted({key for record in records for key in record.plan.evidence_ids})])
        write_rows(stage / "assessments.jsonl", mapping)
        write_json(stage / "binding.json", binding)
        write_json(stage / "voice-dossier.json", voice_dossier(store, character))
        display_note = ("默认显示完整回复；修订版每条回复均须包含“" + "、".join(character.required_reply_terms)
                        + "”。可展开去掉姓名和称呼的版本，单独判断人物感。"
                        if character.required_reply_terms else "默认遮去姓名和固定称呼，可展开原始回复。")
        write_review_page(stage / "review.html", character.name + " · 语气修订对照", [
            {"key": "pairs", "title": "同一开场：旧版与修订版", "mode": "pair", "rows": pairs,
             "instructions": "A 是旧版，B 是修订版；这是公开对照，不是盲评。" + display_note
                             + "主要判断表达、反应和关系是否像角色；允许选择都不合格。这些是教师试写，尚未训练模型。"},
            {"key": "dialogues", "title": "补充短对话", "mode": "dialogue",
             "rows": [r for r in dialogues if r["turns"] > 1],
             "instructions": "补充互相关心与日常打趣的情境，观察不同关系下的反应。原文支持表达参考，"
                             "不表示新对话曾在剧情中发生。这些判断仅用于校准人物感，不会批准扩量或训练。"}], binding,
            require_reason=False)
        write_json(stage / "manifest.json", {"kind": "character_voice_preview_v1",
            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(Path(output).resolve()), "comparisons": len(pairs),
            "supplemental_dialogues": len(dialogues) - len(pairs),
            "automatic_review_passed": sum(r["automatic_review_passed"] for r in mapping),
            "training_accepted": False, "human_review_pending": True}
