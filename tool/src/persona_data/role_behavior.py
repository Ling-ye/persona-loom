"""Measure every reply's self-name, immersive identity and original-line singing."""
from __future__ import annotations

from .free_singing_metrics import LyricCatalog
from .persona_policy import self_reference_body


def behavior_metrics(records, recipe, library):
    catalog = LyricCatalog(library) if recipe.lyrics.enabled else None
    rows = []
    for record in records:
        review = record.get("review", {})
        checks = review.get("role_review", {}).get("expression", {}).get("persona_compliance",
                     review.get("persona_compliance", []))
        indexed = {c["assistant_turn"]: c for c in checks}
        answers = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
        for i, answer in enumerate(answers):
            body = answer.rsplit(recipe.lyrics.suffix, 1)[0] if recipe.lyrics.enabled else answer
            check = indexed.get(i, {})
            named = bool(recipe.persona.self_reference and
                         recipe.persona.self_reference in self_reference_body(body)
                         and check.get("self_reference", True))
            singing = catalog.assess(answer) if catalog else {}
            identity = check.get("identity_consistent") is True
            reasons = []
            if recipe.persona.enabled and recipe.persona.self_reference_mode == "required" and not named:
                reasons.append("missing_or_invalid_self_reference")
            if recipe.persona.identity_mode == "immersive" and not identity:
                reasons.append("immersive_identity_failed_or_missing")
            if recipe.lyrics.enabled and not singing.get("singing_present"):
                reasons.append("missing_singing")
            if recipe.lyrics.enabled and not singing.get("strict_valid"):
                reasons.append("invalid_original_lyric")
            rows.append({"sample_id": record["sample_id"], "assistant_turn": i,
                         "self_reference": named, "identity_consistent": identity,
                         "singing_present": bool(singing.get("singing_present")),
                         "original_lyric_valid": bool(singing.get("strict_valid")), "reasons": reasons})
    total = len(rows)
    counts = {key: sum(r[key] for r in rows) for key in
              ("self_reference", "identity_consistent", "singing_present", "original_lyric_valid")}
    return {"assistant_turns": total, "persona_enabled": recipe.persona.enabled,
            "identity_required": recipe.persona.identity_mode == "immersive",
            "singing_enabled": recipe.lyrics.enabled, "self_reference_turns": counts["self_reference"],
            "self_reference_coverage": counts["self_reference"] / total if total else 0,
            "identity_consistency": counts["identity_consistent"] / total if total else 0,
            "singing_coverage": counts["singing_present"] / total if total else 0,
            "original_lyric_validity": counts["original_lyric_valid"] / total if total else 0,
            "behavior_passed": sum(not r["reasons"] for r in rows), "turns": rows}
