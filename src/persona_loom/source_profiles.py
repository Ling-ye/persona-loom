"""Identify the evidence medium from confirmed training sources."""


def source_profile(research, requested="auto"):
    if requested != "auto":
        return requested
    character = research.get("character") or {}
    names = {v.casefold() for v in [character.get("name", ""), *character.get("aliases", [])] if v}
    rows = [
        e
        for e in research.get("evidence", [])
        if e.get("status") == "eligible"
        and e.get("split") == "train"
        and (not names or (e.get("speaker") or "").casefold() in names)
    ]
    reviewed = {
        d["id"] for d in research.get("documents", []) if d.get("media_event") and d.get("media_review")
    }
    if any(e.get("document_id") in reviewed and e.get("attribution") == "first_person" for e in rows):
        return "live_host"
    if any(e.get("attribution") == "character_dialogue" for e in rows):
        return "scripted_character"
    return "general"
