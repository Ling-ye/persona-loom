"""Opt-in production quotas and admission checks; legacy recipes are unchanged."""
import re
from collections import Counter

from .character import character_for, eligible_for_character


def assign_memory_turns(slots):
    """Keep exact turn quotas while giving memory tasks an actual earlier turn."""
    recipients = sorted((s for s in slots if s["category"] == "memory" and s["turns"] == 1),
                        key=lambda s: s["id"])
    priority = {"knowledge": 0, "general": 1, "alignment": 2, "reaction": 3}
    donors = sorted((s for s in slots if s["category"] != "memory" and 2 <= s["turns"] <= 6),
                    key=lambda s: (priority.get(s["category"], 4), s["turns"], s["id"]))
    if len(donors) < len(recipients):
        raise ValueError("Multi-turn memory cannot fit the unchanged turn quotas")
    for recipient, donor in zip(recipients, donors):
        recipient["turns"], donor["turns"] = donor["turns"], recipient["turns"]


def assign_scene_modes(recipe, split, slots):
    families = recipe.production.scene_families[split]
    counters = Counter()
    for category in recipe.token_mixture:
        rows = [s for s in slots if s["category"] == category]
        if category != "knowledge" and len(rows) % 2:
            raise ValueError("Daily/task categories must have even logical dialogue counts")
        for i, slot in enumerate(rows):
            mode = "knowledge" if category == "knowledge" else "daily" if i % 2 == 0 else "task"
            slot.update(scene_mode=mode, interlocutor="default")
            slot["family"] = families[mode][counters[mode] % len(families[mode])]
            counters[mode] += 1
    # Explicit relationship probes, present in both partitions; labels remain teacher-only.
    for slot in [s for s in slots if s["scene_mode"] != "knowledge" and not s.get("identity_focus")][:2]:
        slot["interlocutor"] = "stranger"


def normalized(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def near_duplicate(a, b, threshold=.72):
    a, b = normalized(a), normalized(b)
    if a == b:
        return True
    if min(len(a), len(b)) < 16:
        return False
    x = {a[i:i + 3] for i in range(len(a) - 2)}
    y = {b[i:i + 3] for i in range(len(b) - 2)}
    return len(x & y) / max(1, len(x | y)) >= threshold


def fact_coverage(store, recipe):
    character = character_for(store, recipe=recipe)
    facts = [e for e in store.objects("evidence") if eligible_for_character(e, character, use="fact")]
    counts, groups, topics, gaps = {}, {}, {}, []
    for split, minimum in recipe.production.fact_minimums.items():
        rows = [e for e in facts if e["split"] == split]
        meanings = {normalized(e["meaning"]) for e in rows}
        counts[split] = len(meanings)
        groups[split] = sorted({e["document_id"] for e in rows})
        topics[split] = sorted({e.get("fact_topic") for e in rows if e.get("fact_topic")})
        if len(meanings) < minimum:
            gaps.append({"split": split, "kind": "distinct_facts", "actual": len(meanings), "required": minimum})
    if len(groups["train"]) < recipe.production.minimum_train_groups:
        gaps.append({"split": "train", "kind": "source_groups", "actual": len(groups["train"]),
                     "required": recipe.production.minimum_train_groups})
    missing = set(recipe.production.required_fact_topics) - set(topics["train"])
    if missing:
        gaps.append({"split": "train", "kind": "fact_topics", "missing": sorted(missing)})
    return {"counts": counts, "groups": groups, "topics": topics, "gaps": gaps}


def production_plan_errors(store, recipe, slot, planned):
    errors = []
    if slot.get("primary_fact_id") and "F01" not in planned.fact_ids:
        errors.append("required_primary_fact_not_selected")
    if any(near_duplicate(planned.opening, text) for text in recipe.production.excluded_openings):
        errors.append("opening_reuses_historical_preview")
    for previous in store.objects("plan"):
        if previous["id"] != slot["id"] and near_duplicate(planned.opening, previous["opening"]):
            errors.append("near_duplicate_opening:" + previous["id"])
            break
    return errors


def check_production_records(store, recipe, records, *, complete=False):
    """Fail closed before sealing or expanding; neutral tasks do not count as voice wins."""
    from .character import required_reply_errors
    character = character_for(store, recipe=recipe)
    errors, facts = [], Counter()
    for record in records:
        plan = record["plan"]
        if (recipe.production.version in {"character-production/2", "character-production/3"}
                and plan["category"] == "memory" and plan["turns"] < 2):
            errors.append(record["id"] + ":memory_requires_prior_turn")
        if any(m["role"] not in {"user", "assistant"} for m in record["messages"]):
            errors.append(record["id"] + ":student_roles")
        replies = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
        if len(replies) != plan["turns"] or any(not t.strip() for t in replies):
            errors.append(record["id"] + ":turn_count")
        errors.extend(record["id"] + ":" + e for e in required_reply_errors(character, replies))
        if plan["category"] == "knowledge":
            fact = plan.get("primary_fact_id")
            if not fact or fact not in plan["evidence_ids"]:
                errors.append(record["id"] + ":missing_primary_fact")
            else:
                facts[fact] += 1
        for other in records:
            if (other["id"] < record["id"] and other["plan"]["split"] != plan["split"]
                    and near_duplicate(plan["opening"], other["plan"]["opening"])):
                errors.append(record["id"] + ":cross_split_opening")
    if any(v > recipe.production.primary_fact_max_uses for v in facts.values()):
        errors.append("primary_fact_overused")
    if complete:
        from .pilot import quota_slots
        slots = quota_slots(recipe)
        for keys in (("split", "category"), ("split", "scene_mode"), ("split", "turns")):
            expected = Counter(tuple(s[k] for k in keys) for s in slots)
            actual = Counter(tuple(r["plan"].get(k) for k in keys) for r in records)
            if actual != expected:
                errors.append("quota_mismatch:" + ",".join(keys))
    if errors:
        raise ValueError("Production record checks failed: " + "; ".join(errors[:20]))
    ids = {r["id"] for r in records}
    voice = Counter(r["voice"] for r in store.objects("character_data_review")
                    if r["record_id"] in ids and r.get("audit_round") == "admission")
    return {"dialogues": len(records), "assistant_replies": sum(r["plan"]["turns"] for r in records),
            "voice_results": dict(voice), "neutral_tasks_are_style_passes": False,
            "primary_fact_uses": dict(facts)}
