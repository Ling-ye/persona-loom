"""Selective, source-bound voice revisions; preserved rows keep their real provenance."""
import json
from pathlib import Path

import yaml

from ..models import AdapterError, digest
from .character import character_for, required_reply_errors, voice_dossier
from .contracts import BehaviorPack, CharacterPack, DialogueRecord, PersonaSpec, ScenarioPlan
from .generation import generate_dialogue, review_dialogue, style_references
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows

ENGINE_FILES = ("character_refinement.py", "character.py", "character_prompts.py", "generation.py",
                "contracts.py", "teacher.py", "prompt_packing.py", "review_ui.py")
SPAN_FIELDS = ("source_ids", "source_sha256", "quote", "start", "end", "split", "uses",
               "speaker", "attribution", "canon", "context_before", "context_after", "limitations")


def load_baseline(baseline, source_store):
    baseline = Path(baseline)
    if verify_bundle(baseline).get("kind") not in {"character_voice_preview_v1", "character_refinement_preview_v1"}:
        raise ValueError("Expected a sealed voice preview")
    rows = read_rows(baseline / "records.jsonl")
    records = [DialogueRecord.model_validate(r) for r in rows]
    if len({r.plan.id for r in records}) != len(records) or not records:
        raise ValueError("Baseline plans are missing or duplicated")
    for record in records:
        if (record.plan.student_system_mode != "empty" or not record.messages
                or record.messages[0].role != "user" or record.messages[0].content != record.plan.opening
                or any(m.role not in {"user", "assistant"} for m in record.messages)):
            raise ValueError("Baseline must have an actual user opening and no system")
    if (baseline / "evidence.jsonl").exists():
        evidence = read_rows(baseline / "evidence.jsonl")
        characters = read_rows(baseline / "characters.jsonl")
    else:
        if source_store is None:
            raise ValueError("This older preview requires its source workspace")
        # Old previews did not export their full evidence bank. Verify their original records.
        for row in rows:
            if digest(source_store.get("voice_preview", row["id"])) != digest(row):
                raise ValueError("Baseline record differs from source workspace")
        evidence, characters = source_store.objects("evidence"), source_store.objects("character")
    packs = {c["id"]: CharacterPack.model_validate(c) for c in characters}
    if any(r.plan.character_id not in packs for r in records):
        raise ValueError("Baseline character provenance missing")
    return rows, evidence, characters


def refinement_plans(store, character_id, baseline, review, notes, teacher_identity, source_store=None):
    """Consume delegated decisions, but never treat them as human or training approval."""
    baseline, review = Path(baseline), Path(review)
    originals, source_evidence, source_characters = load_baseline(baseline, source_store)
    character = character_for(store, character_id=character_id)
    if not voice_dossier(store, character):
        raise ValueError("Refinement requires a source-backed voice profile")
    if any((c["character_id"], c["canon_cutoff"]) != (character.character_id, character.canon_cutoff)
           for c in source_characters):
        raise ValueError("Refinement belongs to another character or cutoff")
    if verify_bundle(review).get("kind") != "delegated_character_style_review_v1":
        raise ValueError("Expected a sealed delegated style review")
    rb = json.loads((review / "binding.json").read_text(encoding="utf-8"))
    hashes = {r["id"]: digest(r) for r in originals}
    if (rb["source_bundle_manifest_sha256"] != file_hash(baseline / "manifest.json")
            or rb["record_hashes"] != hashes or not rb.get("review_complete")
            or rb.get("reviewer") != "codex_agent"
            or rb.get("authorization", {}).get("human_review_performed") is not False):
        raise ValueError("Style review is incomplete or belongs to another baseline")
    judgments = read_rows(review / "judgments.jsonl")
    by_id = {r["plan"]["id"]: r for r in originals}
    if (len(judgments) != len(by_id) or {j["id"] for j in judgments} != set(by_id)
            or len({j["id"] for j in judgments}) != len(judgments)):
        raise ValueError("Style decisions are missing or duplicated")
    for j in judgments:
        if (j["decision"] not in {"keep", "revise", "functional_only"}
                or j["record_id"] != by_id[j["id"]]["id"]
                or j["record_sha256"] != hashes[j["record_id"]]):
            raise ValueError("Style decision changed its source record")
    revisions = {j["id"] for j in judgments if j["decision"] == "revise"}
    guidance = yaml.safe_load(Path(notes).read_text(encoding="utf-8"))
    if not isinstance(guidance, dict) or set(guidance) != revisions or not revisions:
        raise ValueError("Opening guidance must cover exactly the requested revisions")
    for key, note in guidance.items():
        if (not isinstance(note, dict) or set(note) != {"opening", "guidance"}
                or note["opening"] != by_id[key]["plan"]["opening"]
                or not isinstance(note["guidance"], list) or not note["guidance"]
                or any(not isinstance(x, str) or not x.strip() for x in note["guidance"])):
            raise ValueError("Guidance must contain only the actual opening and explicit first-turn notes")
    engine_text = {name: Path(__file__).with_name(name).read_bytes().decode("utf-8") for name in ENGINE_FILES}
    binding = {"purpose": "selective_voice_calibration_only", "character_id": character.id,
               "character_sha256": character.fingerprint, "teacher": teacher_identity,
               "engine": {name: digest(body.encode()) for name, body in engine_text.items()},
               "baseline_manifest_sha256": file_hash(baseline / "manifest.json"),
               "style_review_manifest_sha256": file_hash(review / "manifest.json"),
               "opening_guidance": guidance, "decisions": {j["id"]: j["decision"] for j in judgments},
               "required_reply_terms": character.required_reply_terms, "student_system_mode": "empty",
               "training_accepted": False, "human_review_performed": False}
    fingerprint = digest(binding)
    store.put("character_refinement_binding", fingerprint, binding)
    store.put("character_refinement_engine", fingerprint, engine_text)
    evidence = store.objects("evidence")
    sources = {e["id"]: e for e in source_evidence}
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    plans = []
    for row in originals:
        old = ScenarioPlan.model_validate(row["plan"])
        if old.id not in revisions:
            continue
        selected = []
        for eid in old.evidence_ids:
            original = sources[eid]
            matches = [e for e in evidence if all(e.get(k) == original.get(k) for k in SPAN_FIELDS)]
            if not matches:
                raise ValueError("Baseline evidence no longer matches: " + eid)
            selected.append(min(matches, key=lambda e: e["id"]))
        data = {**old.model_dump(), "character_id": character.id, "behavior_id": behavior.id,
                "behavior_sha256": behavior.fingerprint, "run_fingerprint": fingerprint,
                "evidence_ids": list(dict.fromkeys(e["id"] for e in selected)),
                "group_ids": sorted({g for e in selected for g in e["group_ids"]})}
        plans.append(ScenarioPlan.model_validate(data))
    return binding, plans, originals, source_evidence, source_characters


def refine_one(store, teacher, plan):
    character = character_for(store, character_id=plan.character_id)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    binding = store.get("character_refinement_binding", plan.run_fingerprint)
    feedback = []
    # Full multi-turn regeneration gets one attempt: discarded future reviews never enter its opening.
    for attempt in range(3 if plan.turns == 1 else 1):
        record = generate_dialogue(store, teacher, plan, persona, attempt,
            voice_feedback=feedback if attempt else None, opening_revision=binding["opening_guidance"][plan.id])
        for retry in range(3):
            try:
                reviewed = review_dialogue(store, teacher, record)
                break
            except AdapterError as exc:
                if not exc.retryable or retry == 2:
                    raise
        review = reviewed.reviews[-1]
        store.put("character_refinement_attempt", reviewed.id, {
            "record_id": reviewed.id, "attempt": attempt, "automatic_review_passed": review.accepted,
            "review": review.model_dump(), "training_accepted": False})
        if review.accepted:
            break
        feedback.append({"attempt": attempt, "rejected_reply": record.messages[-1].content,
                         "reasons": review.reasons,
                         "voice_assessment": store.get("turn_review", record.id)["voice_assessment"]})
    store.put("character_refinement", reviewed.id, reviewed)
    return reviewed


def write_refinement(store, binding, plans, originals, source_evidence, source_characters, records, output):
    character = character_for(store, character_id=binding["character_id"])
    behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    by_id = {r.plan.id: r for r in records}
    if len(records) != len(plans) or set(by_id) != {p.id for p in plans}:
        raise ValueError("Incomplete or duplicated revisions")
    for p in plans:
        if by_id[p.id].plan != p or digest(binding) != p.run_fingerprint:
            raise ValueError("Revision plan changed")
    combined, pairs, dialogues, kept, assessments = [], [], [], [], []
    source_map = {e["id"]: e for e in source_evidence}
    source_map.update({e["id"]: e for e in store.objects("evidence")})
    used_evidence = set()
    for old in originals:
        pid = old["plan"]["id"]
        revised = pid in by_id
        row = by_id[pid].model_dump(mode="json") if revised else old
        errors = required_reply_errors(character, [m["content"] for m in row["messages"] if m["role"] == "assistant"])
        if errors:
            raise ValueError("Refinement violates required reply terms: " + ", ".join(errors))
        combined.append(row)
        used_evidence.update(row["plan"]["evidence_ids"])
        assessment = {"id": pid, "previous_record_id": old["id"], "record_id": row["id"],
                      "record_sha256": digest(row), "previous_record_sha256": digest(old),
                      "action": "rewritten" if revised else binding["decisions"][pid],
                      "training_accepted": False}
        if not revised:
            assessment["unchanged"] = True
            kept.append({"id": pid, "messages": row["messages"], "category": row["plan"]["category"],
                         "turns": row["plan"]["turns"], "accepted": None, "reason": "",
                         "editorial_note": "原样保留；" + ("仅作功能任务，不计人物风格通过。"
                             if assessment["action"] == "functional_only" else "沿用上轮编辑筛选，未冒充新版生成。")})
        else:
            record = by_id[pid]
            refs = style_references(store, record.plan, behavior)
            used_evidence.update(e["id"] for e in refs.values())
            audit = store.get("turn_review", record.id)
            assessment.update(automatic_review_passed=record.reviews[-1].accepted, turn_review=audit)
            a, b = old["messages"][1]["content"], row["messages"][1]["content"]
            masked = []
            for body in (a, b):
                for marker in (character.name, *character.aliases, character.default_interlocutor):
                    body = body.replace(marker, "")
                masked.append(body)
            pairs.append({"id": pid, "prompt": record.plan.opening, "history": [row["messages"][0]],
                          "A": a, "B": b, "masked_A": masked[0], "masked_B": masked[1],
                          "editorial_note": "；".join(binding["opening_guidance"][pid]["guidance"]),
                          "evidence": list(refs.values()), "winner": None, "reason": ""})
            if record.plan.turns > 1:
                dialogues.append({"id": pid, "messages": row["messages"], "category": record.plan.category,
                                  "turns": record.plan.turns, "evidence": list(refs.values()),
                                  "accepted": None, "reason": "",
                                  "editorial_note": "首轮以后全部基于新回复重新生成；未拼接旧版用户回合。"})
        assessments.append(assessment)
    with artifact_stage(output) as stage:
        write_rows(stage / "records.jsonl", combined)
        write_rows(stage / "pairs.jsonl", pairs)
        write_rows(stage / "assessments.jsonl", assessments)
        write_rows(stage / "evidence.jsonl", [source_map[eid] for eid in sorted(used_evidence)])
        packs = {c["id"]: c for c in [*source_characters, character.model_dump(mode="json")]}
        write_rows(stage / "characters.jsonl", packs.values())
        write_json(stage / "binding.json", binding)
        write_json(stage / "voice-dossier.json", voice_dossier(store, character))
        for name, body in store.get("character_refinement_engine", digest(binding)).items():
            if digest(body.encode()) != binding["engine"][name]:
                raise ValueError("Engine snapshot changed")
            target = stage / "engine" / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(body.encode())
        write_review_page(stage / "review.html", character.name + " · 定向风格修订", [
            {"key": "pairs", "title": "本轮重写对照", "mode": "pair", "rows": pairs,
             "instructions": "A 为上版，B 为本版。比较相同首轮；默认保留博士，可展开去称呼版本。"
                             "修改说明是编辑方向，是否成功仍以正文为准。本页均为教师试样，尚未训练模型。"},
            {"key": "dialogues", "title": "重新生成的完整短对话", "mode": "dialogue", "rows": dialogues,
             "instructions": "后续用户基于实际新回复发言；首轮修改建议只交给首轮生成器，独立审核看实际对话。"},
            {"key": "kept", "title": "上版保留内容", "mode": "dialogue", "rows": kept,
             "instructions": "保留原文、原角色配置和原生成记录；功能任务单列，不强加表演。"}], binding,
            require_reason=False)
        write_json(stage / "manifest.json", {"kind": "character_refinement_preview_v1",
            "files": {p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}})
    return {"output": str(Path(output).resolve()), "conversations": len(combined), "rewritten": len(records),
            "retained": len(kept), "automatic_review_passed_rewrites": sum(r.reviews[-1].accepted for r in records),
            "assistant_replies": sum(m["role"] == "assistant" for r in combined for m in r["messages"]),
            "training_accepted": False, "human_review_performed": False}
