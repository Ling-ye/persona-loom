"""Generic curation of immutable preview records, with no training admission side effect."""
import json
from pathlib import Path

from ..models import digest
from .character import character_for, required_reply_errors
from .pilot_diagnostic import artifact_stage, verify_bundle
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


def collect_previews(store, character_id, selections, output):
    character = character_for(store, character_id=character_id)
    request = json.loads(Path(selections).read_text(encoding="utf-8"))
    if not request or len({(r["bundle"], r["record_id"]) for r in request}) != len(request):
        raise ValueError("Preview selection must contain distinct records")
    records, rows, lineage = [], [], []
    for selection in request:
        root = (Path(selections).parent / selection["bundle"]).resolve()
        manifest = verify_bundle(root)
        if manifest["kind"] not in {"character_voice_preview_v1", "character_refinement_preview_v1"}:
            raise ValueError("Expected a sealed voice/refinement preview")
        candidates = [r for r in read_rows(root / "records.jsonl") if r["id"] == selection["record_id"]]
        if len(candidates) != 1 or digest(candidates[0]) != selection["record_sha256"]:
            raise ValueError("Selected preview record is missing or changed")
        record = candidates[0]
        if record["plan"]["character_id"] != character.id:
            raise ValueError("A preview collection must use one character pack version")
        if not selection.get("reason", "").strip() or selection.get("use") not in {"style", "knowledge", "functional", "reject"}:
            raise ValueError("Each preview selection needs an explicit purpose and reason")
        replies = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
        if any(m["role"] not in {"user", "assistant"} for m in record["messages"]) or required_reply_errors(character, replies):
            raise ValueError("Selected preview violates student input or required reply terms")
        review = store.get("turn_review", record["id"])
        if selection["use"] == "style" and review.get("voice_assessment", {}).get("decision") != "supported":
            raise ValueError("Neutral/rejected output cannot be counted as an accepted style sample")
        records.append(record)
        rows.append({"id": record["id"], "messages": record["messages"], "split": record["plan"]["split"],
                     "turns": record["plan"]["turns"], "category": record["plan"]["category"],
                     "evidence": [store.get("evidence", key) for key in record["plan"]["evidence_ids"]],
                     "turn_review": review, "selection_use": selection["use"], "selection_reason": selection["reason"],
                     "accepted": None, "reason": ""})
        lineage.append({**selection, "bundle_manifest_sha256": file_hash(root / "manifest.json")})
    binding = {"character_sha256": character.fingerprint, "selections_sha256": digest(lineage),
               "training_accepted": False, "purpose": "preview_curation_only"}
    with artifact_stage(output) as stage:
        write_rows(stage / "records.jsonl", records)
        write_rows(stage / "selections.jsonl", lineage)
        write_rows(stage / "samples.jsonl", rows)
        write_json(stage / "binding.json", binding)
        write_review_page(stage / "review.html", character.name + " · 试样整理", [
            {"key": "samples", "title": "同版本试样与证据", "mode": "dialogue", "rows": rows,
             "instructions": "这是可追溯的风格校准档案；分类不代替数据准入或模型人工盲评。"}], binding)
        write_json(stage / "manifest.json", {"kind": "character_preview_collection_v1",
                   "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return {"output": str(Path(output).resolve()), "samples": len(records), "training_accepted": False}
