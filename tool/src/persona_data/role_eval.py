"""Audit actual model responses with separate knowledge and expression judges."""
from __future__ import annotations

import json
from pathlib import Path

from .dataset_io import validate_export
from .experience import reconstruction_evidence
from .generator import CodexCLI
from .models import digest
from .quality import atomic_json
from .recipe import Recipe
from .role_behavior import behavior_metrics
from .role_review import paired_reviews, review_report, run_reviews
from .system_prompts import evaluation_system


def evaluation_payload(provenance, responses, system_variant="frozen"):
    """Use actual generated history, never replace it with reference answers."""
    snapshot = provenance["snapshot"]
    recipe = Recipe.model_validate(snapshot["recipe"])
    if not recipe.experience.enabled:
        raise ValueError("Role evaluation requires an experience-enabled build")
    expected = {r["sample_id"]: r for r in provenance["samples"] if r["split"] == "test" and not r.get("inherited_from")}
    if not expected:
        raise ValueError("The build has no independent test conversations")
    indexed = {}
    for row in responses:
        if set(row) != {"sample_id", "messages"}:
            raise ValueError("Responses require exactly sample_id and messages")
        sid = row["sample_id"]
        if sid in indexed or sid not in expected:
            raise ValueError("Duplicate or unknown test sample_id")
        indexed[sid] = row
    if set(indexed) != set(expected):
        raise ValueError("Responses must cover every test conversation exactly once")
    original_slots = {s["slot_id"]: s for s in snapshot["experience_plan"]}
    slots, candidates, previews, systems = [], [], [], {}
    for sid, reference in expected.items():
        messages = indexed[sid]["messages"]
        systems[sid] = evaluation_system(snapshot, reference, system_variant)
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) and set(m) == {"role", "content"} and isinstance(m["content"], str)
            and (m["role"] == "system" or m["content"].strip()) for m in messages
        ):
            raise ValueError("Invalid response messages")
        if messages and messages[0]["role"] == "system":
            if messages[0] != systems[sid]:
                raise ValueError("Inference system differs from the exported test protocol")
            messages = messages[1:]
        if len(messages) != len(reference["messages"]) - 1 or any(
            m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(messages)
        ):
            raise ValueError("Missing or reordered model dialogue turns")
        if [m for m in messages if m["role"] == "user"] != [
            m for m in reference["messages"] if m["role"] == "user"
        ]:
            raise ValueError("Model evaluation must use the frozen test user messages")
        if any(token in m["content"] for m in messages
               for token in ("<think>", "</think>", "<|im_start|>", "<|im_end|>")):
            raise ValueError("Unstripped model control tokens")
        body = [dict(m) for m in messages]
        if recipe.lyrics.enabled:
            for m in body:
                if m["role"] == "assistant":
                    m["content"] = m["content"].rsplit(recipe.lyrics.suffix, 1)[0]
        slot = original_slots[reference["slot_id"]]
        slots.append(slot | {"slot_id": sid})
        candidates.append({"slot_id": sid, "messages": body})
        previews.append({"slot_id": sid, "messages": messages})
    profile = provenance.get("profile") or {}
    return {
        "purpose": "model_evaluation", "character": snapshot["character"], "slots": slots,
        "system_variant": system_variant, "expected_systems": systems,
        "candidates": candidates,
        "facts": {e["id"]: reconstruction_evidence(e) for e in provenance["evidence"] if e["kind"] == "facts"},
        "experiences": {c["experience_id"]: c for c in snapshot["experience_cards"]},
        "styles": {e["id"]: reconstruction_evidence(e) for e in provenance["evidence"]
                   if e["id"] in profile.get("evidence_ids", [])},
        "profile": profile, "persona": recipe.persona.model_dump(),
        "lyrics": {line["id"]: line for line in (snapshot.get("lyric_library") or {}).get("lines", [])},
        "rendered_previews": previews,
    }


def evaluate_role(config, build_id, responses_path, output, teacher=None, system_variant="frozen"):
    root = Path(config.workspace) / "exports" / build_id
    validate_export(root, character_id=config.character.id, build_id=build_id)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    responses_path, output = Path(responses_path), Path(output)
    responses = [json.loads(line) for line in responses_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = evaluation_payload(provenance, responses, system_variant)
    request = digest([payload, digest(responses_path.read_bytes()),
                      config.generation.model, config.generation.reasoning_effort])
    state_path = output / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["request"] != request:
            raise ValueError("Evaluation inputs changed; use a new output directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use an empty evaluation output directory")
        output.mkdir(parents=True, exist_ok=True)
        state = {"request": request, "axes": {}}
        atomic_json(state_path, state)
    teacher = teacher or CodexCLI(config.generation, output / "teacher_cache")
    try:
        run_reviews(teacher, payload, state["axes"])
    finally:
        atomic_json(state_path, state)
    recipe = Recipe.model_validate(provenance["snapshot"]["recipe"])
    pairs = paired_reviews(state["axes"], payload["slots"], persona=recipe.persona)
    records = [{"sample_id": r["slot_id"], "messages": r["messages"],
                "review": {"role_review": pairs[r["slot_id"]]}} for r in payload["rendered_previews"]]
    behavior = behavior_metrics(records, recipe, provenance["snapshot"].get("lyric_library") or {})
    for turn in behavior["turns"]:
        if turn["reasons"]:
            pair = pairs[turn["sample_id"]]
            pair["accepted"] = False
            pair["reasons"] = sorted(set(pair["reasons"] + ["behavior_" + r for r in turn["reasons"]]))
    report = review_report(pairs.values()) | {
        "build_id": build_id, "character": config.character.id, "scope": "actual model responses to frozen test users",
        "responses_sha256": digest(responses_path.read_bytes()), "reviewer": config.generation.model,
        "scores": pairs, "model_inference_performed": False,
        "behavior": behavior, "system_variant": system_variant,
        "expected_systems": payload["expected_systems"],
        "history_note": "Submitted assistant history is preserved; inference execution is not attested by this audit.",
    }
    atomic_json(output / "responses.json", responses)
    atomic_json(output / "report.json", report)
    return report
