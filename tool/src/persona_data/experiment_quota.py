"""Pure reservation and merge checks for the 400-dialogue experience experiment.

This module does not generate, judge, collect or write data.  A reply is eligible
only when an explicit review binds its content hash to source witnesses.  Witness
shape and hashes are checked here; semantic entailment remains the responsibility
of the named review.  A source ID or an unreviewed Chinese summary is insufficient.

Inputs are JSON-compatible records: ``sample_id``, ``category`` (daily, works,
boundary), ``messages``, ``lyric_ids`` and ``reply_reviews``.  Each review includes
an assistant_turn (zero based), review_id, assistant_content_sha256, accepted,
self_reference_accepted, experience_supported, original_lyric, and witnesses.
Witnesses bind a claim_text in the body to experience_id, source_id, version_id,
version_sha256, quote, quote_sha256, start and end.  Only the system message can
change for historical replay; user and assistant content must remain byte exact.
"""
from __future__ import annotations

import copy
import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence

from .free_singing_metrics import LyricCatalog, normalize
from .models import digest

VERSION = "experience-quota-1.0.0"
SHORT_SYSTEM = "你是ヰ世界情緒，昵称ヰヰ。"
BASE_QUOTAS = {"daily": (180, 72), "works": (100, 40), "boundary": (40, 16)}
PREVIEW_QUOTAS = {"daily": (10, 0), "works": (7, 1), "boundary": (3, 1)}
MAX_LINE_USES = 32
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def content_sha256(text: str) -> str:
    """Raw UTF-8 SHA256 for one source quote or one exact assistant response."""
    if not isinstance(text, str):
        raise ValueError("Content SHA256 requires a text string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_digest(messages: Sequence[Mapping], *, include_system: bool = False) -> str:
    """SHA256 of sorted-key JSON role/content pairs, ignoring only system by default.

    Source version/quote hashes and assistant content hashes are raw UTF-8 SHA256;
    this aggregate digest uses ``models.digest``'s documented JSON representation.
    """
    return digest([{"role": m["role"], "content": m["content"]} for m in messages
                   if include_system or m["role"] != "system"])


def preview_digest(preview: Sequence[Mapping]) -> str:
    """Bind human confirmation to the complete reviewed preview, including sources."""
    return digest(list(preview))


def _messages(sample):
    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Sample needs a nonempty messages list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("Invalid message role")
        if not isinstance(message.get("content"), str):
            raise ValueError("Message content must be a string")
    conversation = messages[1:] if messages[0]["role"] == "system" else messages
    expected = [role for _ in range(len(conversation) // 2) for role in ("user", "assistant")]
    if len(conversation) % 2 or [m["role"] for m in conversation] != expected:
        raise ValueError("Messages must alternate user/assistant after an optional initial system")
    if not 1 <= len(conversation) // 2 <= 3:
        raise ValueError("This experiment allows one to three assistant turns")
    return messages, [m["content"] for m in conversation if m["role"] == "assistant"]


def _system(sample):
    messages, _ = _messages(sample)
    value = messages[0]["content"] if messages[0]["role"] == "system" else ""
    if value not in {"", SHORT_SYSTEM}:
        raise ValueError("System must be empty or the experiment's exact short prompt")
    return value


def _lines(focus_lines, catalog):
    if not isinstance(catalog, LyricCatalog):
        catalog = LyricCatalog(catalog)
    entries = list(focus_lines)
    if len(entries) != 38 or catalog.song_count != 38:
        raise ValueError("Experiment requires exactly 38 focused lines and 38 catalog songs")
    indexed = {}
    for line in entries:
        if not isinstance(line, dict) or not all(isinstance(line.get(k), str) and line[k]
                                               for k in ("id", "song_id", "text")):
            raise ValueError("Focused lines need id, song_id and original text")
        if line["id"] in indexed:
            raise ValueError("Focused-line IDs must be unique")
        matches = catalog.raw.get(line["text"], [])
        if not any(m["song_id"] == line["song_id"] for m in matches):
            raise ValueError("Focused lyric is not an attributed original catalog line")
        indexed[line["id"]] = copy.deepcopy(line)
    if len({line["song_id"] for line in entries}) != 38:
        raise ValueError("Each focused line must belong to a different song")
    if len({normalize(line["text"]) for line in entries}) != 38:
        raise ValueError("Focused lines must have distinct canonical text; aliases share one cap")
    return indexed, catalog


def _witness(witness, body):
    fields = ("experience_id", "source_id", "version_id", "version_sha256", "quote",
              "quote_sha256", "claim_text")
    if not isinstance(witness, dict) or not all(isinstance(witness.get(k), str) and witness[k]
                                               for k in fields):
        raise ValueError("Each reply needs a complete original source witness")
    start, end = witness.get("start"), witness.get("end")
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError("Source witness has invalid original positions")
    if end - start != len(witness["quote"]) or content_sha256(witness["quote"]) != witness["quote_sha256"]:
        raise ValueError("Source witness quote hash or span does not match")
    if not _SHA256.fullmatch(witness["version_sha256"]):
        raise ValueError("Source witness needs a version SHA256")
    if witness["claim_text"] not in body:
        raise ValueError("Reviewed public-experience claim is absent from this reply's body")


def validate_reviewed_sample(sample, catalog, *, self_reference="ヰヰ"):
    """Check structural eligibility, never fabricate semantic or human acceptance."""
    if not isinstance(sample, dict) or not isinstance(sample.get("sample_id"), str) or not sample["sample_id"]:
        raise ValueError("Sample needs a stable sample_id")
    if sample.get("category") not in BASE_QUOTAS:
        raise ValueError("Sample category must be daily, works or boundary")
    _, replies = _messages(sample)
    _system(sample)
    lyric_ids, reviews = sample.get("lyric_ids"), sample.get("reply_reviews")
    if (not isinstance(lyric_ids, list) or len(lyric_ids) != len(replies)
            or not all(isinstance(key, str) and key for key in lyric_ids)):
        raise ValueError("Every assistant turn needs a lyric_id")
    if not isinstance(reviews, list) or len(reviews) != len(replies):
        raise ValueError("Every assistant turn needs its own explicit review")
    if not isinstance(catalog, LyricCatalog):
        catalog = LyricCatalog(catalog)
    canonical = []
    for i, (content, review) in enumerate(zip(replies, reviews)):
        if (not isinstance(review, dict) or type(review.get("assistant_turn")) is not int
                or review["assistant_turn"] != i):
            raise ValueError("Reply reviews must bind every assistant turn in order")
        if not isinstance(review.get("review_id"), str) or not review["review_id"]:
            raise ValueError("Reply eligibility requires a named review")
        if review.get("assistant_content_sha256") != content_sha256(content):
            raise ValueError("Review does not bind the current assistant content")
        if any(review.get(key) is not True for key in
               ("accepted", "self_reference_accepted", "experience_supported", "original_lyric")):
            raise ValueError("Reply has not passed the three explicit eligibility requirements")
        assessed = catalog.assess(content)
        if not assessed["strict_valid"]:
            raise ValueError("Each reply must end in one exact original catalog lyric")
        stripped = content.rstrip()
        body = stripped.rsplit("\n", 1)[0] if "\n" in stripped else ""
        if self_reference not in body:
            raise ValueError("Self-reference must occur in body, not only system or lyrics")
        witnesses = review.get("witnesses")
        if not isinstance(witnesses, list) or not witnesses:
            raise ValueError("Each reply requires source-bound public-experience witnesses")
        for witness in witnesses:
            _witness(witness, body)
        canonical.append(normalize(assessed["lyric"]))
    return {"turns": len(replies), "canonical_lyrics": canonical,
            "user_assistant_sha256": messages_digest(sample["messages"])}


def _slot(slot_id, category, turns, origin, **extra):
    return {"slot_id": slot_id, "category": category, "turns": turns,
            "split": "train", "origin": origin, **extra}


def _allocate_lyrics(slots, line_order, remaining, seed, *, cap_mode=False):
    """Choose distinct lines within each dialogue while consuming exact/capped budgets."""
    for slot in slots:
        chosen = []
        for turn in range(slot["turns"]):
            options = [key for key in line_order if remaining[key] > 0 and key not in chosen]
            if not options:
                raise ValueError("Lyric capacity cannot supply distinct lines for this dialogue")
            # Largest remaining budget is balanced and consumes exact quotas without stranding a line.
            key = min(options, key=lambda key: (-remaining[key], digest([seed, slot["slot_id"], turn, key])))
            chosen.append(key)
            remaining[key] -= 1
        slot["lyric_ids"] = chosen
    if not cap_mode and any(remaining.values()):
        raise ValueError("Focused lyric quotas were not fully allocated")


def make_quota_plan(preview, replay_candidates, focus_lines, catalog, *, approval, seed=42):
    """Reserve an approved 20, fill exact quotas, and expose replay gaps explicitly.

    ``approval`` must contain human_style_confirmed=True, reviewer_kind='human',
    review_id and preview_sha256=preview_digest(preview).  Eligible replay candidates
    include sample, original_messages, source_sample_id, source_dataset_sha256,
    eligibility_review_id, eligible=True.  Rejected candidates use eligible=False
    with nonempty rejection_reasons.  No source review is performed by this function.
    """
    preview, replay_candidates = copy.deepcopy(list(preview)), copy.deepcopy(list(replay_candidates))
    if type(seed) is not int:
        raise ValueError("Planning seed must be an integer")
    if not isinstance(approval, dict) or approval.get("human_style_confirmed") is not True:
        raise ValueError("Preview must be explicitly style-confirmed before full-data planning")
    if (approval.get("reviewer_kind") != "human" or not isinstance(approval.get("review_id"), str)
            or not approval["review_id"]):
        raise ValueError("Preview confirmation requires an actual named human review")
    if approval.get("preview_sha256") != preview_digest(preview):
        raise ValueError("Human confirmation belongs to a different preview")
    lines, catalog = _lines(focus_lines, catalog)
    if len(preview) != 20:
        raise ValueError("Confirmed preview must contain exactly 20 dialogues")
    seen_ids, seen_content = set(), set()
    category_counts, multi_counts, lyric_counts = Counter(), Counter(), Counter()
    slots = []
    for sample in preview:
        reviewed = validate_reviewed_sample(sample, catalog)
        if sample["sample_id"] in seen_ids or reviewed["user_assistant_sha256"] in seen_content:
            raise ValueError("Duplicate preview IDs or conversations")
        seen_ids.add(sample["sample_id"])
        seen_content.add(reviewed["user_assistant_sha256"])
        turns, category = reviewed["turns"], sample["category"]
        if turns not in {1, 3}:
            raise ValueError("Base preview requires single or three-turn dialogues")
        category_counts[category] += 1
        multi_counts[category] += turns == 3
        for key, canonical in zip(sample["lyric_ids"], reviewed["canonical_lyrics"]):
            if key not in lines or normalize(lines[key]["text"]) != canonical:
                raise ValueError("Preview lyrics must bind the focused original lines")
            lyric_counts[key] += 1
        slots.append(_slot(sample["sample_id"], category, turns, "approved_preview",
                           lyric_ids=sample["lyric_ids"], system_prompt=_system(sample),
                           messages_sha256=messages_digest(sample["messages"], include_system=True),
                           reviewed_sample_sha256=digest(sample)))
    if any((category_counts[c], multi_counts[c]) != quota for c, quota in PREVIEW_QUOTAS.items()):
        raise ValueError("Preview must reserve daily10/0, works7/1 and boundary3/1 (total/three-turn)")
    if sum(s["system_prompt"] == "" for s in slots) != 15:
        raise ValueError("Preview must reserve exactly 15 empty and 5 short systems")

    line_order = sorted(lines, key=lambda key: digest([seed, "focus", key]))
    forced = [key for key in line_order if lyric_counts[key] > 15]
    if any(n > 16 for n in lyric_counts.values()) or len(forced) > 6:
        raise ValueError("Preview oversubscribes the focused 15/16-use quotas")
    extra = set(forced + [key for key in line_order if key not in forced][:6 - len(forced)])
    target = {key: 15 + (key in extra) for key in line_order}
    remaining = Counter({key: target[key] - lyric_counts[key] for key in line_order})
    new_base = []
    for category, (total, triples) in BASE_QUOTAS.items():
        reserved_total, reserved_triples = PREVIEW_QUOTAS[category]
        for turns, count in ((1, total - triples - reserved_total + reserved_triples),
                             (3, triples - reserved_triples)):
            for i in range(count):
                new_base.append(_slot(f"base-{category}-{turns}-{i:03d}", category, turns, "new_base"))
    _allocate_lyrics(new_base, line_order, remaining, seed)
    slots.extend(new_base)

    eligible, rejected, provenance_ids = [], [], set()
    for candidate in replay_candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Replay candidate must be a JSON object")
        if candidate.get("eligible") is False:
            reasons = candidate.get("rejection_reasons")
            if not isinstance(reasons, list) or not reasons or not all(isinstance(r, str) and r for r in reasons):
                raise ValueError("Rejected replay candidates must retain explicit rejection reasons")
            rejected.append(copy.deepcopy(candidate))
            continue
        if candidate.get("eligible") is not True:
            raise ValueError("Replay eligibility must be explicitly reviewed")
        for key in ("source_sample_id", "source_dataset_sha256", "eligibility_review_id"):
            if not isinstance(candidate.get(key), str) or not candidate[key]:
                raise ValueError("Eligible replay needs original dataset and named review provenance")
        if not _SHA256.fullmatch(candidate["source_dataset_sha256"]):
            raise ValueError("Replay original dataset SHA256 is invalid")
        original = candidate.get("original_messages")
        if not isinstance(original, list) or not original:
            raise ValueError("Replay needs original messages for unchanged-body validation")
        # Validate original messages separately; arbitrary extra system messages cannot disappear into the hash.
        _messages({"messages": original})
        sample = candidate.get("sample")
        reviewed = validate_reviewed_sample(sample, catalog)
        if reviewed["user_assistant_sha256"] != messages_digest(original):
            raise ValueError("Original replay user/assistant bodies were changed")
        provenance = (candidate["source_dataset_sha256"], candidate["source_sample_id"])
        if provenance in provenance_ids or reviewed["user_assistant_sha256"] in seen_content:
            raise ValueError("Replay duplicates an approved preview or another original conversation")
        provenance_ids.add(provenance)
        seen_content.add(reviewed["user_assistant_sha256"])
        eligible.append((candidate, reviewed))
    eligible.sort(key=lambda row: digest([seed, row[0]["source_dataset_sha256"], row[0]["source_sample_id"]]))
    all_uses = Counter(normalize(lines[key]["text"]) for key in target for _ in range(target[key]))
    selected, quota_excluded, cap_excluded = [], [], []
    for candidate, reviewed in eligible:
        if len(selected) == 80:
            quota_excluded.append((candidate, reviewed))
            continue
        proposed = all_uses + Counter(reviewed["canonical_lyrics"])
        violations = {key: n for key, n in proposed.items() if n > MAX_LINE_USES}
        if violations:
            cap_excluded.append({"source_sample_id": candidate["source_sample_id"],
                "source_dataset_sha256": candidate["source_dataset_sha256"],
                "eligibility_review_id": candidate["eligibility_review_id"],
                "reason": "canonical_lyric_cap", "would_exceed_counts": violations,
                "semantic_review_rejected": False})
            continue
        selected.append((candidate, reviewed))
        all_uses = proposed
    replay_slots = []
    for candidate, reviewed in selected:
        sample = candidate["sample"]
        replay_slots.append(_slot("replay-" + digest([candidate["source_dataset_sha256"],
                                                     candidate["source_sample_id"]])[:20],
            sample["category"], reviewed["turns"], "unchanged_replay", lyric_ids=sample["lyric_ids"],
            source_sample_id=candidate["source_sample_id"], source_dataset_sha256=candidate["source_dataset_sha256"],
            eligibility_review_id=candidate["eligibility_review_id"],
            preserved_user_assistant_sha256=reviewed["user_assistant_sha256"]))
    fallback = [_slot(f"reinforcement-new-works-1-{i:03d}", "works", 1, "new_replay_gap")
                for i in range(80 - len(selected))]
    capacity = Counter({key: MAX_LINE_USES - all_uses[normalize(lines[key]["text"])] for key in line_order})
    _allocate_lyrics(fallback, line_order, capacity, seed, cap_mode=True)
    for slot in fallback:
        all_uses.update(normalize(lines[key]["text"]) for key in slot["lyric_ids"])
    slots.extend(replay_slots + fallback)
    if len({s["slot_id"] for s in slots}) != 400:
        raise ValueError("Reserved and generated slot IDs collide")
    pending = sorted([s for s in slots if s["origin"] != "approved_preview"],
                     key=lambda s: digest([seed, "systems", s["slot_id"]]))
    for i, slot in enumerate(pending):
        slot["system_prompt"] = "" if i < 285 else SHORT_SYSTEM
    return {"version": VERSION, "seed": seed, "preview_approval": copy.deepcopy(approval),
            "slots": slots, "train_dialogues": 400, "base_dialogues": 320, "base_replies": 576,
            "reserved_preview": 20, "new_base_dialogues": len(new_base), "replay_count": len(selected),
            "new_replay_gap_count": len(fallback), "reinforcement_dialogues": 80,
            "replay_rejections": rejected,
            "eligible_replay_cap_exclusions": cap_excluded,
            "eligible_replay_not_selected": [row[0]["source_sample_id"] for row in quota_excluded],
            "system_counts": {"empty": 300, "short": 100}, "focus_target_counts": target,
            "preview_focus_counts": dict(lyric_counts), "train_canonical_lyric_counts": dict(all_uses),
            "validation_dialogues": 50,
            "validation_capacity_by_canonical_line": {key: MAX_LINE_USES - n for key, n in all_uses.items()},
            "unobserved_canonical_line_capacity": MAX_LINE_USES,
            "max_train_validation_line_uses": MAX_LINE_USES, "inference_whitelist": False,
            "semantic_acceptance_claimed_by_planner": False}


def _validate_plan_shape(plan):
    """A changed or incomplete serialized plan cannot silently relax the experiment."""
    if (not isinstance(plan, dict) or plan.get("version") != VERSION
            or plan.get("train_dialogues") != 400 or plan.get("validation_dialogues") != 50):
        raise ValueError("Unknown or altered experiment quota plan")
    slots = plan.get("slots")
    if not isinstance(slots, list) or len(slots) != 400 or any(not isinstance(s, dict) for s in slots):
        raise ValueError("Quota plan must reserve exactly 400 slots")
    origins = Counter(slot.get("origin") for slot in slots)
    replay_count = plan.get("replay_count")
    if (type(replay_count) is not int or not 0 <= replay_count <= 80
            or origins != Counter({"approved_preview": 20, "new_base": 300,
                                   "unchanged_replay": replay_count, "new_replay_gap": 80 - replay_count})):
        # Counter treats absent zero-count keys as zero, preserving R=0 and R=80.
        raise ValueError("Quota plan changed preview, base or replay/gap counts")
    base = [slot for slot in slots if slot["origin"] in {"approved_preview", "new_base"}]
    total = Counter(slot.get("category") for slot in base)
    multi = Counter(slot.get("category") for slot in base if slot.get("turns") == 3)
    if (any(slot.get("turns") not in {1, 3} for slot in base)
            or any((total[c], multi[c]) != value for c, value in BASE_QUOTAS.items())
            or set(total) != set(BASE_QUOTAS)):
        raise ValueError("Quota plan changed base category or multi-turn counts")
    if any(slot.get("category") != "works" or slot.get("turns") != 1
           for slot in slots if slot["origin"] == "new_replay_gap"):
        raise ValueError("New replay-gap samples must be works single-turn dialogues")
    if Counter(slot.get("system_prompt") for slot in slots) != {"": 300, SHORT_SYSTEM: 100}:
        raise ValueError("Quota plan changed the 300 empty / 100 short systems")
    targets = plan.get("focus_target_counts", {})
    if len(targets) != 38 or Counter(targets.values()) != {15: 32, 16: 6}:
        raise ValueError("Quota plan changed the 576 focused lyric targets")


def verify_quota_plan(plan, preview, replay_candidates, focus_lines, catalog):
    """Recreate a serialized reservation from its reviewed inputs before generation.

    A caller loading a reservation file must retain the exact confirmed preview
    and replay input manifest; a boolean copied into a plan is not confirmation.
    This check remains read-only and performs no semantic or human review itself.
    """
    preview, replay_candidates = list(preview), list(replay_candidates)
    _validate_plan_shape(plan)
    rebuilt = make_quota_plan(preview, replay_candidates, focus_lines, catalog,
                              approval=plan.get("preview_approval"), seed=plan.get("seed"))
    if digest(plan) != digest(rebuilt):
        raise ValueError("Serialized quota plan differs from its confirmed preview or reviewed replay inputs")
    return {"passed": True, "plan_sha256": digest(plan),
            "preview_sha256": preview_digest(preview), "replay_inputs_sha256": digest(list(replay_candidates)),
            "semantic_acceptance_claimed_by_planner": False}


def audit_merged(plan, train, validation, catalog, focus_lines):
    """Reject incomplete/altered merges; enforce the cap on every catalog line/alias."""
    _validate_plan_shape(plan)
    lines, catalog = _lines(focus_lines, catalog)
    if len(train) != 400 or len(validation) != 50:
        raise ValueError("Final merge requires exactly 400 train and 50 validation dialogues")
    slots = {slot["slot_id"]: slot for slot in plan["slots"]}
    if len(slots) != 400 or len({s.get("sample_id") for s in train}) != 400:
        raise ValueError("Training sample/slot IDs must be unique")
    all_counts, base_counts, seen = Counter(), Counter(), set()
    for sample in train:
        slot = slots.get(sample.get("sample_id"))
        if slot is None:
            raise ValueError("Training sample was not reserved in this plan")
        reviewed = validate_reviewed_sample(sample, catalog)
        if sample["category"] != slot["category"] or reviewed["turns"] != slot["turns"]:
            raise ValueError("Merged category or turn count changed its reserved quota")
        if _system(sample) != slot["system_prompt"] or sample["lyric_ids"] != slot["lyric_ids"]:
            raise ValueError("Merged system or lyric IDs changed their reserved allocation")
        if slot["origin"] == "approved_preview":
            if digest(sample) != slot["reviewed_sample_sha256"]:
                raise ValueError("Approved preview content or review provenance changed")
        if slot["origin"] == "unchanged_replay":
            if reviewed["user_assistant_sha256"] != slot["preserved_user_assistant_sha256"]:
                raise ValueError("Original replay user/assistant bodies were changed during merge")
        else:
            for key, actual in zip(sample["lyric_ids"], reviewed["canonical_lyrics"]):
                if key not in lines or normalize(lines[key]["text"]) != actual:
                    raise ValueError("Focused lyric ID does not bind the merged original lyric")
        if slot["origin"] in {"approved_preview", "new_base"}:
            base_counts.update(sample["lyric_ids"])
        if reviewed["user_assistant_sha256"] in seen:
            raise ValueError("Duplicate training conversation")
        seen.add(reviewed["user_assistant_sha256"])
        all_counts.update(reviewed["canonical_lyrics"])
    if dict(base_counts) != plan["focus_target_counts"]:
        raise ValueError("Base 576 replies do not consume the reserved 15/16 focused-line quotas")
    val_ids = set()
    for sample in validation:
        if sample.get("sample_id") in val_ids or sample.get("sample_id") in slots:
            raise ValueError("Validation IDs overlap or repeat")
        val_ids.add(sample.get("sample_id"))
        reviewed = validate_reviewed_sample(sample, catalog)
        if reviewed["user_assistant_sha256"] in seen:
            raise ValueError("Validation duplicates a training or validation conversation")
        seen.add(reviewed["user_assistant_sha256"])
        all_counts.update(reviewed["canonical_lyrics"])
    over = {key: n for key, n in all_counts.items() if n > MAX_LINE_USES}
    if over:
        raise ValueError("Merged train/validation exceeds the canonical 32-use lyric cap")
    return {"passed": True, "train_dialogues": 400, "validation_dialogues": 50,
            "canonical_lyric_counts": dict(all_counts), "base_focus_counts": dict(base_counts),
            "maximum_line_uses": max(all_counts.values()),
            "train_sha256": digest(train), "validation_sha256": digest(validation),
            "exact_duplicates_checked": True, "near_duplicate_audit_required_separately": True,
            "semantic_acceptance_claimed_by_planner": False}
