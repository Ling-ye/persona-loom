"""Original fixtures exercise reservation and merge contracts without model generation."""
import copy
import hashlib
from collections import Counter

import pytest

from persona_data.experiment_quota import (
    SHORT_SYSTEM,
    audit_merged,
    content_sha256,
    make_quota_plan,
    messages_digest,
    preview_digest,
    validate_reviewed_sample,
    verify_quota_plan,
)
from persona_data.free_singing_metrics import LyricCatalog, normalize
from persona_data.models import digest


@pytest.fixture
def bank():
    lines = [dict(id=f"line-{i:02d}", song_id=f"song-{i:02d}", text=f"原創測試の歌 {i:02d}")
             for i in range(38)]
    songs = [dict(work_id=line["song_id"], full_text=line["text"] + "\n原創共通の副歌",
                  version_id=f"version-{i:02d}") for i, line in enumerate(lines)]
    return lines, LyricCatalog({"songs": songs})


def test_individual_content_hash_is_raw_utf8_and_not_json_framed():
    text = 'ヰヰの「原創テスト」\n♪ original test'
    assert content_sha256(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert content_sha256(text) != digest({"content": text})
    with pytest.raises(ValueError, match="text string"):
        content_sha256({"content": text})


def make_sample(sample_id, category, lyric_ids, lines, *, system="", shared=False):
    indexed = {line["id"]: line for line in lines}
    messages, reviews = [dict(role="system", content=system)], []
    for i, key in enumerate(lyric_ids):
        body = f"ヰヰは作品『{sample_id}-{i}』を公開したよ。"
        lyric = "原創共通の副歌" if shared else indexed[key]["text"]
        answer = body + "\n♪ " + lyric
        messages += [dict(role="user", content=f"{sample_id}-{i}の作品について教えて。"),
                     dict(role="assistant", content=answer)]
        reviews.append(dict(assistant_turn=i, review_id=f"review-{sample_id}-{i}",
            assistant_content_sha256=content_sha256(answer), accepted=True, self_reference_accepted=True,
            experience_supported=True, original_lyric=True, witnesses=[dict(
                experience_id=f"experience-{sample_id}", source_id="original_test_source",
                version_id=f"source-version-{sample_id}", version_sha256=content_sha256(body),
                quote=body, quote_sha256=content_sha256(body), start=0, end=len(body), claim_text=body)]))
    return dict(sample_id=sample_id, category=category, messages=messages,
                lyric_ids=lyric_ids, reply_reviews=reviews)


def preview(lines):
    rows, cursor = [], 0
    groups = [("daily", [1] * 10), ("works", [1] * 6 + [3]), ("boundary", [1, 1, 3])]
    for category, turns_list in groups:
        for turns in turns_list:
            keys = [lines[i]["id"] for i in range(cursor, cursor + turns)]
            rows.append(make_sample(f"preview-{len(rows):02d}", category, keys, lines,
                                    system="" if len(rows) < 15 else SHORT_SYSTEM))
            cursor += turns
    return rows


def approval(rows):
    return dict(human_style_confirmed=True, reviewer_kind="human", review_id="explicit-test-human",
                preview_sha256=preview_digest(rows))


def replay(lines, i, *, turns=1, shared=False, lyric_id=None):
    ids = [f"historical-alias-{i}-{j}" for j in range(turns)] if shared else [
        lyric_id or lines[(i + j) % 38]["id"] for j in range(turns)]
    sample = make_sample(f"historical-{i}", "works", ids, lines, shared=shared)
    original = copy.deepcopy(sample["messages"])
    original[0]["content"] = "Historical long system is permitted only in the original record."
    return dict(eligible=True, sample=sample, original_messages=original,
                source_sample_id=f"old-{i}", source_dataset_sha256=digest("historical-dataset"),
                eligibility_review_id=f"replay-review-{i}")


def plan(bank, replays=()):
    lines, catalog = bank
    rows = preview(lines)
    return make_quota_plan(rows, replays, lines, catalog, approval=approval(rows)), rows


def materialize(quota, rows, replays, lines):
    reserved = {row["sample_id"]: row for row in rows}
    old = {row["source_sample_id"]: row["sample"] for row in replays if row["eligible"]}
    result = []
    for slot in quota["slots"]:
        if slot["origin"] == "approved_preview":
            result.append(copy.deepcopy(reserved[slot["slot_id"]]))
        elif slot["origin"] == "unchanged_replay":
            row = copy.deepcopy(old[slot["source_sample_id"]])
            row["sample_id"] = slot["slot_id"]
            row["messages"][0]["content"] = slot["system_prompt"]
            result.append(row)
        else:
            result.append(make_sample(slot["slot_id"], slot["category"], slot["lyric_ids"], lines,
                                      system=slot["system_prompt"]))
    return result


def validation(lines, *, shared_first=False):
    return [make_sample(f"validation-{i}", "works", [lines[i % 38]["id"]], lines,
                        shared=shared_first and i == 0) for i in range(50)]


def test_preview_reserves_exact_remaining_counts_and_systems(bank):
    quota, rows = plan(bank)
    assert quota == make_quota_plan(rows, [], *bank, approval=approval(rows))
    assert len(quota["slots"]) == 400
    assert quota["new_base_dialogues"] == 300
    assert quota["replay_count"] == 0 and quota["new_replay_gap_count"] == 80
    assert Counter(s["origin"] for s in quota["slots"]) == {
        "approved_preview": 20, "new_base": 300, "new_replay_gap": 80}
    base = [s for s in quota["slots"] if s["origin"] in {"approved_preview", "new_base"}]
    assert sum(s["turns"] for s in base) == 576
    assert Counter(s["category"] for s in base) == {"daily": 180, "works": 100, "boundary": 40}
    assert Counter(s["category"] for s in base if s["turns"] == 3) == {
        "daily": 72, "works": 40, "boundary": 16}
    new = [s for s in base if s["origin"] == "new_base"]
    assert Counter((s["category"], s["turns"]) for s in new) == {
        ("daily", 1): 98, ("daily", 3): 72, ("works", 1): 54, ("works", 3): 39,
        ("boundary", 1): 22, ("boundary", 3): 15}
    assert Counter(s["system_prompt"] for s in quota["slots"]) == {"": 300, SHORT_SYSTEM: 100}
    assert Counter(quota["focus_target_counts"].values()) == {15: 32, 16: 6}
    assert sum(quota["preview_focus_counts"].values()) == 24
    assert all(len(set(s["lyric_ids"])) == s["turns"] for s in base)
    assert not quota["semantic_acceptance_claimed_by_planner"] and not quota["inference_whitelist"]


@pytest.mark.parametrize("change, message", [
    (lambda value: value.update(human_style_confirmed=False), "style-confirmed"),
    (lambda value: value.update(reviewer_kind="automatic"), "human review"),
    (lambda value: value.update(preview_sha256="different"), "different preview"),
])
def test_style_gate_cannot_be_faked_or_reused(bank, change, message):
    lines, catalog = bank
    rows = preview(lines)
    confirmation = approval(rows)
    change(confirmation)
    with pytest.raises(ValueError, match=message):
        make_quota_plan(rows, [], lines, catalog, approval=confirmation)


def test_wrong_preview_count_category_turns_and_system_rejected(bank):
    lines, catalog = bank
    rows = preview(lines)
    with pytest.raises(ValueError, match="exactly 20"):
        make_quota_plan(rows[:-1], [], lines, catalog, approval=approval(rows[:-1]))
    rows[0]["category"] = "works"
    with pytest.raises(ValueError, match="Preview must reserve"):
        make_quota_plan(rows, [], lines, catalog, approval=approval(rows))
    rows = preview(lines)
    rows[0] = make_sample("preview-00", "daily", ["line-00", "line-01"], lines)
    with pytest.raises(ValueError, match="single or three-turn"):
        make_quota_plan(rows, [], lines, catalog, approval=approval(rows))
    rows = preview(lines)
    rows[0]["messages"][0]["content"] = SHORT_SYSTEM
    with pytest.raises(ValueError, match="15 empty"):
        make_quota_plan(rows, [], lines, catalog, approval=approval(rows))


def test_preview_oversubscribed_focused_line_rejected(bank):
    lines, catalog = bank
    rows = preview(lines)
    for i, row in enumerate(rows):
        rows[i] = make_sample(row["sample_id"], row["category"], ["line-00"] * len(row["lyric_ids"]),
                              lines, system=row["messages"][0]["content"])
    with pytest.raises(ValueError, match="oversubscribes"):
        make_quota_plan(rows, [], lines, catalog, approval=approval(rows))


@pytest.mark.parametrize("field", ["accepted", "self_reference_accepted", "experience_supported", "original_lyric"])
def test_every_replay_reply_needs_explicit_eligibility(bank, field):
    lines, catalog = bank
    candidate = replay(lines, 100, turns=3)
    candidate["sample"]["reply_reviews"][1][field] = False
    rows = preview(lines)
    with pytest.raises(ValueError, match="explicit eligibility"):
        make_quota_plan(rows, [candidate], lines, catalog, approval=approval(rows))


def test_variable_replay_count_and_reasoned_gap(bank):
    lines, _ = bank
    candidates = [replay(lines, i, turns=(i % 3) + 1) for i in range(12)]
    rejected = dict(eligible=False, source_sample_id="old-rejected", rejection_reasons=["missing per-turn experience"])
    candidates.append(rejected)
    quota, rows = plan(bank, candidates)
    assert quota["replay_count"] == 12 and quota["new_replay_gap_count"] == 68
    assert quota["replay_rejections"] == [rejected]
    train = materialize(quota, rows, candidates, lines)
    report = audit_merged(quota, train, validation(lines), bank[1], lines)
    assert report["passed"] and report["maximum_line_uses"] <= 32
    replay_slots = [s for s in quota["slots"] if s["origin"] == "unchanged_replay"]
    assert sum(s["turns"] for s in replay_slots) == 24
    original_by_id = {c["source_sample_id"]: c["original_messages"] for c in candidates if c["eligible"]}
    for slot in replay_slots:
        sample = next(s for s in train if s["sample_id"] == slot["slot_id"])
        assert messages_digest(sample["messages"]) == messages_digest(original_by_id[slot["source_sample_id"]])


def test_replay_selection_is_deterministic_at_eighty_and_does_not_mutate_inputs(bank):
    lines, _ = bank
    candidates = [replay(lines, 1000 + i) for i in range(91)]
    before = digest(candidates)
    quota, _ = plan(bank, candidates)
    reverse_quota, _ = plan(bank, list(reversed(candidates)))
    assert quota == reverse_quota
    assert quota["replay_count"] == 80 and quota["new_replay_gap_count"] == 0
    assert len(quota["eligible_replay_not_selected"]) == 11
    assert digest(candidates) == before


def test_six_extra_focused_uses_respect_already_confirmed_sixteen_uses(bank):
    lines, catalog = bank
    rows = preview(lines)
    for i, row in enumerate(rows[:16]):
        rows[i] = make_sample(row["sample_id"], row["category"], ["line-00"], lines,
                              system=row["messages"][0]["content"])
    quota = make_quota_plan(rows, [], lines, catalog, approval=approval(rows))
    assert quota["focus_target_counts"]["line-00"] == 16
    assert quota["preview_focus_counts"]["line-00"] == 16
    assert not any("line-00" in slot["lyric_ids"] for slot in quota["slots"]
                   if slot["origin"] == "new_base")


@pytest.mark.parametrize("mutation, message", [
    (lambda c: c.pop("original_messages"), "original messages"),
    (lambda c: c.pop("eligibility_review_id"), "named review provenance"),
    (lambda c: c.update(source_dataset_sha256="unfixed"), "SHA256"),
    (lambda c: c.update(eligible=None), "explicitly reviewed"),
    (lambda c: c["original_messages"][1].update(content="a different historical question"), "bodies were changed"),
    (lambda c: c["sample"]["reply_reviews"][0]["witnesses"].clear(), "source-bound"),
    (lambda c: c["sample"]["reply_reviews"][0]["witnesses"][0].update(start=1), "span"),
    (lambda c: c["sample"]["reply_reviews"][0].update(assistant_content_sha256="stale"), "bind"),
])
def test_invalid_replay_provenance_is_not_treated_as_a_valid_sample(bank, mutation, message):
    candidate = replay(bank[0], 101)
    mutation(candidate)
    with pytest.raises(ValueError, match=message):
        plan(bank, [candidate])


def test_rejected_replay_still_requires_failure_reason(bank):
    with pytest.raises(ValueError, match="rejection reasons"):
        plan(bank, [dict(eligible=False)])


def test_body_name_and_original_lyric_are_independent_from_review_flags(bank):
    lines, catalog = bank
    sample = make_sample("body-name", "works", ["line-00"], lines)
    sample["messages"][2]["content"] = "作品を公開したよ。\n♪ " + lines[0]["text"]
    sample["reply_reviews"][0]["assistant_content_sha256"] = content_sha256(sample["messages"][2]["content"])
    with pytest.raises(ValueError, match="Self-reference"):
        validate_reviewed_sample(sample, catalog)
    sample = make_sample("bad-lyric", "works", ["line-00"], lines)
    sample["messages"][2]["content"] += "造詞"
    sample["reply_reviews"][0]["assistant_content_sha256"] = content_sha256(sample["messages"][2]["content"])
    with pytest.raises(ValueError, match="exact original"):
        validate_reviewed_sample(sample, catalog)


def test_duplicate_preview_and_replay_rejected(bank):
    candidate = replay(bank[0], 103)
    with pytest.raises(ValueError, match="duplicates"):
        plan(bank, [candidate, candidate])
    lines, catalog = bank
    rows = preview(lines)
    rows[1] = copy.deepcopy(rows[0])
    with pytest.raises(ValueError, match="Duplicate preview"):
        make_quota_plan(rows, [], lines, catalog, approval=approval(rows))


def test_cap_covers_nonfocus_lines_and_different_historical_ids(bank):
    lines, catalog = bank
    candidates = [replay(lines, 500 + i, shared=True) for i in range(32)]
    quota, rows = plan(bank, candidates)
    assert quota["train_canonical_lyric_counts"][normalize("原創共通の副歌")] == 32
    train = materialize(quota, rows, candidates, lines)
    with pytest.raises(ValueError, match="32-use"):
        audit_merged(quota, train, validation(lines, shared_first=True), catalog, lines)
    capped, _ = plan(bank, candidates + [replay(lines, 999, shared=True)])
    assert capped["replay_count"] == 32 and capped["new_replay_gap_count"] == 48
    assert len(capped["eligible_replay_cap_exclusions"]) == 1
    assert not capped["eligible_replay_cap_exclusions"][0]["semantic_review_rejected"]


def test_cap_limited_original_replay_fills_the_real_gap_without_rewriting(bank):
    lines, catalog = bank
    baseline, _ = plan(bank)
    key = next(key for key, count in baseline["focus_target_counts"].items() if count == 15)
    candidates = [replay(lines, 800 + i, lyric_id=key) for i in range(19)]
    before = digest(candidates)
    quota, rows = plan(bank, candidates)
    assert quota["replay_count"] == 17 and quota["new_replay_gap_count"] == 63
    assert len(quota["eligible_replay_cap_exclusions"]) == 2
    canonical = normalize(next(line["text"] for line in lines if line["id"] == key))
    assert quota["train_canonical_lyric_counts"][canonical] == 32
    assert all(entry["reason"] == "canonical_lyric_cap" and entry["would_exceed_counts"][canonical] == 33
               for entry in quota["eligible_replay_cap_exclusions"])
    train = materialize(quota, rows, candidates, lines)
    # Validation must respect the reserved cap, too; use other original lines.
    val_lines = [line for line in lines if line["id"] != key]
    val = [make_sample(f"validation-cap-{i}", "works", [val_lines[i % 37]["id"]], lines) for i in range(50)]
    assert audit_merged(quota, train, val, catalog, lines)["passed"]
    assert digest(candidates) == before


def test_cap_counts_punctuation_variants_as_the_same_canonical_original_line(bank):
    lines, _ = bank
    catalog = LyricCatalog({"songs": [dict(work_id=line["song_id"],
        full_text=line["text"] + "\n原創共通の副歌\n原創共通、の副歌") for line in lines]})
    candidates = [replay(lines, 700 + i, shared=True) for i in range(32)]
    rows = preview(lines)
    quota = make_quota_plan(rows, candidates, lines, catalog, approval=approval(rows))
    train = materialize(quota, rows, candidates, lines)
    val = validation(lines, shared_first=True)
    val[0]["messages"][2]["content"] = val[0]["messages"][2]["content"].replace(
        "原創共通の副歌", "原創共通、の副歌")
    val[0]["reply_reviews"][0]["assistant_content_sha256"] = content_sha256(val[0]["messages"][2]["content"])
    with pytest.raises(ValueError, match="32-use"):
        audit_merged(quota, train, val, catalog, lines)


def test_final_merge_cannot_change_confirmed_preview_or_original_replay(bank):
    lines, catalog = bank
    candidates = [replay(lines, 110)]
    quota, rows = plan(bank, candidates)
    train = materialize(quota, rows, candidates, lines)
    train[0]["reply_reviews"][0]["review_id"] = "replacement-review"
    with pytest.raises(ValueError, match="Approved preview"):
        audit_merged(quota, train, validation(lines), catalog, lines)
    train = materialize(quota, rows, candidates, lines)
    old = next(s for s in train if s["sample_id"].startswith("replay-"))
    old["messages"][1]["content"] = "altered old question"
    with pytest.raises(ValueError, match="bodies were changed"):
        audit_merged(quota, train, validation(lines), catalog, lines)


def test_final_merge_checks_counts_and_cross_split_exact_duplicates(bank):
    lines, catalog = bank
    quota, rows = plan(bank)
    train = materialize(quota, rows, [], lines)
    with pytest.raises(ValueError, match="exactly 400"):
        audit_merged(quota, train[:-1], validation(lines), catalog, lines)
    val = validation(lines)
    val[0] = copy.deepcopy(train[0])
    val[0]["sample_id"] = "heldout-copy"
    with pytest.raises(ValueError, match="duplicates"):
        audit_merged(quota, train, val, catalog, lines)


def test_serialized_plan_cannot_relax_total_or_category_quotas(bank):
    lines, catalog = bank
    quota, rows = plan(bank)
    train = materialize(quota, rows, [], lines)
    quota["slots"][0]["category"] = "works"
    with pytest.raises(ValueError, match="base category"):
        audit_merged(quota, train, validation(lines), catalog, lines)


def test_serialized_reservation_must_reconstruct_from_actual_reviewed_inputs(bank):
    lines, catalog = bank
    candidates = [replay(lines, 130)]
    quota, rows = plan(bank, candidates)
    assert verify_quota_plan(quota, rows, candidates, lines, catalog)["passed"]
    quota["slots"][0]["messages_sha256"] = digest("changed approved transcript")
    with pytest.raises(ValueError, match="differs from its confirmed"):
        verify_quota_plan(quota, rows, candidates, lines, catalog)


def test_bank_must_verify_original_attribution_and_distinct_canonical_lines(bank):
    lines, catalog = bank
    rows = preview(lines)
    wrong = copy.deepcopy(lines)
    wrong[0]["text"] = "fabricated original line"
    with pytest.raises(ValueError, match="attributed original"):
        make_quota_plan(rows, [], wrong, catalog, approval=approval(rows))
    wrong = copy.deepcopy(lines)
    for entry in wrong[:2]:
        entry["text"] = "原創共通の副歌"
    with pytest.raises(ValueError, match="distinct canonical"):
        make_quota_plan(rows, [], wrong, catalog, approval=approval(rows))
