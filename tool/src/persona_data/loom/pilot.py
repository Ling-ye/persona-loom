"""Pilot quotas, evidence reservations, immutable run identity and cumulative state."""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from ..models import canonical, digest
from .contracts import BehaviorPack, EvidenceItem
from .store import file_hash, read_rows, write_json

SKILLS = ("补充信息", "纠正误解", "表达分歧", "只想分享", "话题切换", "记忆更新", "信息不足")


def minimum_fact_count(turns):
    """At least one fresh factual angle for each two planned replies."""
    return (turns + 1) // 2


def natural_evidence(store):
    result = {}
    intervals = {}
    for item in store.objects("natural_evidence"):
        e = EvidenceItem.model_validate(store.get("evidence", item["evidence_id"]))
        receipt = store.get("source_review", item["review_id"])
        if (e.status != "eligible" or e.human_verification != item["review_id"]
                or receipt["reviewer"] != "human" or receipt["label"]["decision"] not in {"accept", "revise"}):
            raise ValueError("Natural interaction lacks a bound human source confirmation")
        candidate = store.get("source_candidate", item["candidate_id"])
        if receipt["candidate_sha256"] != digest(candidate) or receipt["candidate_id"] != item["candidate_id"]:
            raise ValueError("Natural interaction confirmation is bound to a different clip")
        for start, end in intervals.setdefault(e.document_id, []):
            if max(start, candidate["start_seconds"]) < min(end, candidate["end_seconds"]):
                raise ValueError("Overlapping source clips cannot be counted as distinct interactions")
        intervals[e.document_id].append((candidate["start_seconds"], candidate["end_seconds"]))
        result[e.id] = e
    return result


def reservations(store, recipe):
    if not recipe.pilot:
        return {"evidence_ids": [], "groups": [], "suite_sha256": None}
    root = Path(recipe.pilot.reserved_suite)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != expected:
            raise ValueError("Frozen evaluation suite changed")
    cases = read_rows(root / "cases.jsonl")
    if recipe.input_policy:
        from .identity_evaluation import verify_suite
        manifest = verify_suite(root)
        if manifest["purpose"] != "heldout" or not manifest.get("counterpart"):
            raise ValueError("No-identity training reserves both independent evaluation partitions")
        counterpart = Path(manifest["counterpart"])
        other = verify_suite(counterpart)
        if (other["purpose"] != "development"
                or file_hash(counterpart / "manifest.json") != manifest["counterpart_sha256"]):
            raise ValueError("Reserved development counterpart changed")
        cases += read_rows(root / "context-cases.jsonl") + read_rows(root / "regression.jsonl")
        cases += read_rows(counterpart / "cases.jsonl") + read_rows(counterpart / "context-cases.jsonl")
    # Known training facts are intentionally allowed; held-out evidence is not.
    refs = sorted({e for c in cases if c.get("knowledge_status") == "unseen_fact"
                   for e in c.get("evidence_ids", [])})
    groups = {c.get("group_id", c["id"]) for c in cases}
    for ref in refs:
        e = store.get("evidence", ref)
        groups.update(e["group_ids"])
        groups.add("document:" + e["document_id"])
    return {"evidence_ids": refs, "groups": sorted(groups),
            "suite_sha256": file_hash(root / "manifest.json"),
            "case_ids": [c["id"] for c in cases]}


def source_isolation(evidence):
    split_of = {}
    for e in evidence:
        keys = set(e.group_ids) | {"document:" + e.document_id, "url:" + canonical(e.url)}
        for key in keys:
            if split_of.setdefault(key, e.split) != e.split:
                raise ValueError("Evidence source/event crosses splits: " + key)
    return split_of


def quota_slots(recipe):
    from .planning import FAMILIES, allocation
    rng = random.Random(recipe.seed)
    slots = []
    for split, count in recipe.targets.items():
        categories = [k for k, n in allocation(count, recipe.planned_count_weights or recipe.token_mixture).items()
                      for _ in range(n)]
        lengths = []
        for bucket, n in allocation(count, recipe.turn_mixture).items():
            low, high = (1, 1) if bucket == "1" else map(int, bucket.split("-"))
            # Cycle every length before reuse; a 12-turn probe is guaranteed.
            values = list(range(low, high + 1))
            rng.shuffle(values)
            lengths.extend(values[i % len(values)] for i in range(n))
        rng.shuffle(categories)
        rng.shuffle(lengths)
        subset = []
        for index, (category, turns) in enumerate(zip(categories, lengths, strict=True)):
            subset.append({"id": f"{recipe.id}:{split}:{index:04d}", "split": split, "category": category,
                           "turns": turns, "family": FAMILIES[split][index % len(FAMILIES[split])],
                           "history_skill": SKILLS[index % len(SKILLS)], "natural": False})
        if recipe.pilot:
            aligned = [s for s in subset if s["category"] == "alignment"]
            for s in aligned[:recipe.pilot.natural_alignment.get(split, 0)]:
                s["natural"] = True
            remaining = recipe.pilot.natural_dialogues.get(split, 0) - sum(s["natural"] for s in subset)
            others = [s for s in subset if s["category"] != "alignment"]
            if remaining < 0 or remaining > len(others):
                raise ValueError("Impossible natural-dialogue quota")
            for s in others[:remaining]:
                s["natural"] = True
        if recipe.input_policy:
            policy = recipe.input_policy
            # Assign before diagnostic reordering, without changing topic/turn quotas.
            context_count = count - round(count * policy.empty_fraction)
            candidates = sorted(subset, key=lambda s: (s["category"] != "memory", s["id"]))
            contextual = {s["id"] for s in candidates[:context_count]}
            for s in subset:
                s.update(input_policy=policy.version,
                         student_system_mode="context_only" if s["id"] in contextual else "empty",
                         identity_focus=None)
            focus_slots = list(subset)
            random.Random(recipe.seed + (1 if split == "validation" else 0)).shuffle(focus_slots)
            # Preserve the original question goal in alignment scenes where possible.
            focus_slots.sort(key=lambda s: s["category"] == "alignment")
            n_probe = math.ceil(count * policy.identity_probe_fraction)
            n_refuse = math.ceil(count * policy.identity_refusal_fraction)
            if n_probe + n_refuse > count:
                raise ValueError("Rounded identity quotas exceed available slots")
            for s in focus_slots[:n_probe]:
                s["identity_focus"] = "confirm"
            for s in focus_slots[n_probe:n_probe + n_refuse]:
                s["identity_focus"] = "refuse_switch"
        slots.extend(subset)
    # The first twelve are a diagnostic curriculum, not merely the first source group.
    selected = []
    predicates = [lambda s: s["turns"] == 12]
    predicates += [lambda s, k=k: s["category"] == k for k in recipe.token_mixture]
    predicates += [lambda s: s["turns"] == 1, lambda s: 2 <= s["turns"] <= 6,
                   lambda s: s["split"] == "validation"]
    for predicate in predicates:
        candidate = next((s for s in slots if s not in selected and predicate(s)), None)
        if candidate:
            selected.append(candidate)
    return selected + [s for s in slots if s not in selected]


def similarity(query, text):
    def grams(value):
        return {value[i:i + 2] for i in range(max(0, len(value) - 1))}
    a, b = grams(query), grams(text)
    return len(a & b) / max(1, len(a))


def evidence_slots(store, recipe):
    slots = quota_slots(recipe)
    natural = natural_evidence(store)
    reservation = reservations(store, recipe)
    reserved_refs, reserved_groups = set(reservation["evidence_ids"]), set(reservation["groups"])
    evidence = [EvidenceItem.model_validate(r) for r in store.objects("evidence")
                if r["status"] == "eligible" and set(r["uses"]) & {"fact", "expression", "reaction"}]
    source_isolation(evidence)
    evidence = [e for e in evidence if e.split in recipe.targets and e.id not in reserved_refs
                and not set(e.group_ids) & reserved_groups]
    interactions = {i["evidence_id"]: i for i in store.objects("interaction")}
    usage, gaps = Counter(), []
    maximum = recipe.pilot.max_interaction_uses if recipe.pilot else 3
    # Allocate scarce question-bearing natural fragments before unconstrained slots.
    for slot in sorted(slots, key=lambda s: (s["category"] != "alignment", not s["natural"], s["id"])):
        pool = [e for e in evidence if e.split == slot["split"] and e.id in interactions
                and ("expression" in e.uses or "reaction" in e.uses)
                and ((e.id in natural) == slot["natural"])
                and (slot["category"] != "alignment" or interactions[e.id]["question"])
                and usage[e.id] < maximum]
        query = slot["family"] + slot["history_skill"]
        pool.sort(key=lambda e: (-similarity(query, e.meaning + e.context_before), usage[e.id], e.id))
        if not pool:
            gaps.append({"slot_id": slot["id"], "reason": "no_unused_matching_interaction"})
            continue
        primary = pool[0]
        usage[primary.id] += 1
        facts = [e for e in evidence if e.split == slot["split"] and "fact" in e.uses]
        query += primary.meaning
        facts.sort(key=lambda e: (-similarity(query, e.meaning + e.quote), e.id))
        if len(facts) < minimum_fact_count(slot["turns"]):
            gaps.append({"slot_id": slot["id"], "reason": "insufficient_public_experiences"})
            continue
        slot["primary"] = primary.model_dump(mode="json")
        slot["interaction"] = interactions[primary.id]
        slot["fact_pool"] = [e.model_dump(mode="json") for e in facts[:24]]
    return slots, gaps, reservation


def preflight(store, recipe):
    if not recipe.pilot:
        raise ValueError("Pilot preflight needs an explicit pilot policy")
    natural = natural_evidence(store)
    gaps = []
    counts, sources = {}, {}
    for split in recipe.targets:
        items = [e for e in natural.values() if e.split == split]
        counts[split] = len(items)
        sources[split] = len({e.document_id for e in items})
        for kind, actual, required in (
            ("confirmed_interactions", counts[split], recipe.pilot.natural_interactions.get(split, 0)),
            ("independent_sources", sources[split], recipe.pilot.natural_sources.get(split, 0)),
        ):
            if actual < required:
                gaps.append({"split": split, "kind": kind, "actual": actual, "required": required})
    slots, allocation_gaps, reservation = evidence_slots(store, recipe)
    gaps.extend(allocation_gaps)
    report = {"recipe_id": recipe.id, "ready": not gaps, "confirmed_interactions": counts,
              "independent_sources": sources, "gaps": gaps, "reserved_suite_sha256": reservation["suite_sha256"],
              "category_quotas": {split: dict(Counter(s["category"] for s in slots if s["split"] == split))
                                  for split in recipe.targets},
              "turn_quotas": {split: dict(Counter("1" if s["turns"] == 1 else "2-6" if s["turns"] <= 6 else "7-12"
                                                for s in slots if s["split"] == split)) for split in recipe.targets},
              "warmup": [{k: s[k] for k in ("id", "split", "category", "turns", "history_skill")} for s in slots[:12]],
              "status": "ready_to_plan" if not gaps else "waiting_for_source_material"}
    write_json(store.root / (recipe.id + "-preflight.json"), report)
    return report


def run_binding(store, recipe, persona, teacher):
    directory = Path(__file__).parent
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    names = ("pilot.py", "planning.py", "generation.py", "contracts.py", "context.py",
             "teacher.py", "segmentation.py", "token_worker.py")
    if recipe.optimization:
        names += ("execution.py", "optimized_generation.py", "suffix_repair.py", "repair.py", "prompt_packing.py", "store.py",
                  "tokenization.py", "optimization_versions.py", "../generator.py")
        teacher.optimization = recipe.optimization
        teacher.prompt_profile = recipe.optimization.prompt_profile
    if pack.user_style:
        names += ("user_style.py",)
    if recipe.input_policy:
        names += ("input_policy.py",)
    binding = {"recipe": recipe.model_dump(mode="json"), "persona_sha256": digest(persona.model_dump(mode="json")),
               "evidence_snapshot": digest(store.objects("evidence")),
               "interactions_snapshot": digest(store.objects("interaction")),
               "songs_snapshot": digest(store.objects("song")),
               "behavior_sha256": pack.fingerprint,
               "teacher": teacher.identity, "engine": {n: file_hash(directory / n) for n in names},
               "evaluation_reservation": reservations(store, recipe)}
    if hasattr(teacher, "backend"):
        binding["teacher_config_sha256"] = digest(teacher.backend.config.model_dump(mode="json"))
    binding["id"] = digest(binding)
    # A changed run must get a new recipe ID before any teacher calls happen.
    store.put("run_binding", recipe.id, binding)
    return binding


def progress(store, recipe, *, persist=True):
    plans = [p for p in store.objects("plan") if p["id"].startswith(recipe.id + ":")]
    accepted = [r for r in store.objects("accepted") if r["plan"]["id"].startswith(recipe.id + ":")]
    outcomes = [r for r in store.objects("attempt_outcome") if r["recipe_id"] == recipe.id]
    failures = [r for r in store.objects("technical_failure") if r["recipe_id"] == recipe.id]
    ids = {r["plan"]["id"] for r in accepted}
    counts = Counter(r["plan"]["split"] for r in accepted)
    result = {"recipe_id": recipe.id, "planned": len(plans), "accepted": len(ids), "counts": dict(counts),
              "targets": recipe.targets, "gaps": {s: max(0, n - counts[s]) for s, n in recipe.targets.items()},
              "semantic_rejections": sum(r["status"] == "rejected" for r in outcomes),
              "technical_failures": len(failures),
              "complete": all(counts[s] == n for s, n in recipe.targets.items()),
              "status": "awaiting_release_checks" if all(counts[s] == n for s, n in recipe.targets.items())
                        else "pilot_incomplete"}
    if persist:
        write_json(store.root / (recipe.id + "-progress.json"), result)
    return result
