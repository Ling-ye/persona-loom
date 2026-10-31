"""Twelve real samples and source comparisons, explicitly awaiting human decisions."""
import json
from pathlib import Path

from ..models import digest
from .character import character_for, title_for
from .contracts import BehaviorPack, ScenarioPlan
from .generation import style_references
from .pilot import quota_slots
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


def sample_bundle(store, recipe, output):
    character = character_for(store, recipe=recipe)
    warmup = [s["id"] for s in quota_slots(recipe)[:12]]
    by_id = {r["plan"]["id"]: r for r in store.objects("accepted")}
    if set(warmup) - by_id.keys():
        raise ValueError("The first twelve slots must all pass source and turn review before human review")
    records = [by_id[key] for key in warmup]
    def visible_evidence(record):
        # Legacy fixtures and packs without a voice dossier retain their old shape.
        evidence = {e: store.get("evidence", e) for e in record["plan"]["evidence_ids"]}
        if character.voice_facets:
            behavior = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
            refs = style_references(store, ScenarioPlan.model_validate(record["plan"]), behavior)
            evidence.update({e["id"]: e for e in refs.values()})
        return list(evidence.values())

    rows = [{"id": r["id"], "plan_id": r["plan"]["id"], "record_sha256": digest(r),
             "messages": r["messages"], "category": r["plan"]["category"],
             "split": r["plan"].get("split"), "turns": r["plan"].get("turns"),
             "identity_focus": r["plan"].get("identity_focus"),
             "boundary_focus": r["plan"].get("boundary_focus"),
             "evidence": visible_evidence(r),
             "turn_review": store.get("turn_review", r["id"]), "accepted": None, "reason": ""} for r in records]
    binding = {"recipe_id": recipe.id, "recipe_sha256": digest(recipe.model_dump(mode="json")),
               "character_id": character.id, "character_sha256": character.fingerprint,
               "records": {r["id"]: digest(r) for r in records}}
    with artifact_stage(output) as stage:
        write_rows(stage / "samples.jsonl", rows)
        write_json(stage / "binding.json", binding)
        write_review_page(stage / "review.html", title_for(store, "首批12段与证据核对"), [
            {"key": "samples", "title": "逐段审阅",
             "instructions": "确认语气、行为、世界与时间边界；展开原文对照。保存草稿后由 import-character-samples 导入。",
             "mode": "dialogue", "rows": rows}], binding)
        write_json(stage / "manifest.json", {"kind": "character_samples_v1",
                                            "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(Path(output).resolve()), "samples": 12, "human_review_pending": True}


def import_samples(store, recipe, bundle, draft, *, reviewer="human", authorization_id=None):
    from .character_authorization import delegated_fields
    delegated = delegated_fields(store, recipe, reviewer, authorization_id, "data_admission")
    bundle = Path(bundle)
    manifest = verify_bundle(bundle)
    if manifest.get("kind") != "character_samples_v1":
        raise ValueError("Expected character sample review bundle")
    binding = json.loads((bundle / "binding.json").read_text(encoding="utf-8"))
    values = json.loads(Path(draft).read_text(encoding="utf-8"))
    if (values.get("binding") != binding or binding["recipe_sha256"] != digest(recipe.model_dump(mode="json"))
            or binding["character_id"] != recipe.character_id):
        raise ValueError("Review belongs to another recipe/character/bundle")
    rows = read_rows(bundle / "samples.jsonl")
    labels = values.get("labels", {})
    if len(rows) != 12 or set(labels) != {"samples:" + r["id"] for r in rows}:
        raise ValueError("All twelve samples require a human decision")
    decisions = []
    for row in rows:
        current = store.get("accepted", row["plan_id"])
        if digest(current) != row["record_sha256"]:
            raise ValueError("Reviewed sample changed")
        label = labels["samples:" + row["id"]]
        if (set(label) != {"accepted", "reason"} or type(label["accepted"]) is not bool
                or not isinstance(label["reason"], str) or not label["reason"].strip()):
            raise ValueError("Each human decision requires accepted and a reason")
        decisions.append({"record_id": row["id"], "record_sha256": row["record_sha256"], **label})
    receipt = {**binding, **delegated, "plan_ids": [r["plan_id"] for r in rows], "reviewer": reviewer,
               "bundle_sha256": file_hash(bundle / "manifest.json"), "decisions": decisions,
               "approved": all(d["accepted"] for d in decisions)}
    if recipe.production and receipt["approved"]:
        from .character_data_review import first_pass_report
        report = first_pass_report(store, recipe, [store.get("accepted", r["plan_id"]) for r in rows])
        if report["first_pass"] < recipe.production.pilot_first_pass_minimum:
            raise ValueError("Production pilot needs at least 10/12 first-pass samples without semantic repair")
        receipt["first_pass_report"] = report
    store.put("character_sample_review", digest(receipt), receipt)
    return {"review_id": digest(receipt), "approved": receipt["approved"], "samples": len(rows)}
