"""A completed choice is evidence, but is not a reason or an expansion approval."""
import json

import pytest
from test_loom_pipeline import record

from persona_data.loom.calibration import import_calibration
from persona_data.loom.calibration_feedback import ASSETS, analyze_draft, wilson_interval
from persona_data.loom.contracts import DatasetRelease, OptimizationPolicy, PilotPolicy, Recipe
from persona_data.loom.store import Store, file_hash, read_rows, write_json, write_rows
from persona_data.loom.training import approved_calibration
from persona_data.models import digest


@pytest.fixture
def inputs(tmp_path):
    release, bundle = tmp_path / "release", tmp_path / "bundle"
    release.mkdir()
    bundle.mkdir()
    sources, pairs, mappings, alternatives, multi, labels = [], [], [], [], [], {}
    for i in range(2):
        source = record(2).model_dump(mode="json")
        source["id"] = f"source-{i}"
        source["plan"]["id"] = f"TEST:train:{i}"
        source["messages"][-2]["content"] = f"TEST distinct question {i}"
        sources.append(source)
        alternative = json.loads(json.dumps(source))
        alternative["id"] = f"alternative-{i}"
        alternative["messages"][-1]["content"] = "TEST alternative"
        pairs.append({"id": str(i), "history": source["messages"][:-1],
                      "A": source["messages"][-1]["content"], "B": "TEST alternative",
                      "winner": None, "reason": ""})
        mappings.append({"id": str(i), "record_id": source["id"], "A": "original", "B": "alternative",
            "alternative_record_id": alternative["id"], "category": source["plan"]["category"],
            "teacher_winner": "A", "teacher_reason": "TEST model reason"})
        alternatives.append({"pair_id": str(i), "source_record_id": source["id"], "candidate": alternative})
        multi.append({"id": source["id"], "messages": source["messages"], "accepted": None, "reason": ""})
        labels[f"blind-pairs:{i}"] = {"winner": "B" if i else "A"}
        labels[f"multi-turn:{source['id']}"] = {"accepted": i == 0}
    write_rows(release / "conversations.jsonl", sources)
    recipe = Recipe(id="TEST", targets={"train": 2}, pilot=PilotPolicy(reserved_suite="TEST",
                    natural_interactions={"train": 0}, natural_sources={"train": 0},
                    natural_dialogues={"train": 0}, natural_alignment={"train": 0}),
                    optimization=OptimizationPolicy())
    write_json(release / "recipe.json", recipe)
    manifest = DatasetRelease(id="TEST", behavior_id="TEST", behavior_sha256="behavior", persona_sha256="persona",
        recipe_sha256=digest(recipe.model_dump()), files={
            "conversations.jsonl": file_hash(release / "conversations.jsonl"),
            "recipe.json": file_hash(release / "recipe.json")},
        counts={"train": 2}, targets={"train": 2}, complete=True, audit_status="awaiting_human_calibration",
        statistics={}, created_at="TEST")
    write_json(release / "manifest.json", manifest)
    for name, rows in (("blind-pairs.jsonl", pairs), ("private-mapping.jsonl", mappings),
                       ("multi-turn.jsonl", multi), ("private-alternatives.jsonl", alternatives),
                       ("private-candidate-reviews.jsonl", []), ("private-annotation-normalizations.jsonl", [])):
        write_rows(bundle / name, rows)
    binding = {"recipe_sha256": digest(recipe.model_dump()), "behavior_sha256": "behavior", "pairs": 2, "dialogues": 2,
               "release_manifest_sha256": file_hash(release / "manifest.json"),
               **{field: file_hash(bundle / name) for name, field in ASSETS.items()}}
    write_json(bundle / "binding.json", binding)
    draft = tmp_path / "draft.json"
    write_json(draft, {"binding": binding, "labels": labels})
    return bundle, draft, release, tmp_path / "output"


def test_choice_only_feedback_keeps_raw_source_missing_reasons_and_no_approval(tmp_path, inputs):
    bundle, draft, release, output = inputs
    with Store(tmp_path / "store") as store:
        result = analyze_draft(store, bundle, draft, release, output)
        report = store.get("calibration_feedback", result["id"])
        assert report["summary"]["pairs"] == 2 and report["summary"]["agreed"] == 1
        assert report["summary"]["agreement"] == .5
        assert report["summary"]["preferred"] == {"original": 1, "alternative": 1}
        assert report["decisive_preferences"]["original_win_rate"] == .5
        assert report["reasons_missing"] == 4 and not report["reasons_complete"]
        assert report["multi_turn"] == {"reviewed": 2, "accepted": 1}
        assert (output / "review-draft.json").read_bytes() == draft.read_bytes()
        assert all(row["human_reason"] is None for row in read_rows(output / "cases.jsonl"))
        assert all(row["reason"] == "" for row in read_rows(output / "pair-selections.jsonl"))
        assert not approved_calibration(store)
        assert not store.objects("calibration") and not store.objects("human_review")
        assert not store.objects("accepted") and not report["approved_for_expansion"]
        for name, sha in json.loads((output / "manifest.json").read_text())["files"].items():
            assert file_hash(output / name) == sha
        with pytest.raises(ValueError, match="immutable"):
            analyze_draft(store, bundle, draft, release, output)
        with pytest.raises(ValueError, match="winner and reason"):
            import_calibration(store, bundle, output / "pair-selections.jsonl", output / "multi-turn-selections.jsonl")


@pytest.mark.parametrize("change", ["binding", "missing", "extra", "empty", "null_reason", "numeric_reason",
                                   "false_winner", "array_winner", "numeric_acceptance", "unknown_field"])
def test_invalid_draft_does_not_register_or_export(tmp_path, inputs, change):
    bundle, draft, release, output = inputs
    data = json.loads(draft.read_text())
    if change == "binding":
        data["binding"]["recipe_sha256"] = "OTHER"
    elif change == "missing":
        del data["labels"]["blind-pairs:0"]
    elif change == "extra":
        data["labels"]["OTHER"] = {"winner": "A"}
    elif change == "numeric_acceptance":
        data["labels"]["multi-turn:source-0"]["accepted"] = 1
    elif change == "unknown_field":
        data["labels"]["blind-pairs:0"]["A"] = "MODIFIED"
    elif change in {"null_reason", "numeric_reason"}:
        data["labels"]["blind-pairs:0"]["reason"] = None if change == "null_reason" else 1
    else:
        data["labels"]["blind-pairs:0"]["winner"] = {"empty": None, "false_winner": False, "array_winner": []}[change]
    write_json(draft, data)
    with Store(tmp_path / "store") as store:
        with pytest.raises(ValueError):
            analyze_draft(store, bundle, draft, release, output)
        assert not store.objects("calibration_feedback") and not output.exists()


def test_duplicate_draft_key_is_not_silently_overwritten(tmp_path, inputs):
    bundle, draft, release, output = inputs
    text = draft.read_text().replace('"winner": "A"', '"winner": "A", "winner": "B"', 1)
    draft.write_text(text)
    with Store(tmp_path / "store") as store:
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            analyze_draft(store, bundle, draft, release, output)
        assert not output.exists()


@pytest.mark.parametrize("asset", list(ASSETS))
def test_changed_bundle_asset_is_rejected(tmp_path, inputs, asset):
    bundle, draft, release, output = inputs
    (bundle / asset).write_text("CHANGED")
    with Store(tmp_path / "store") as store:
        with pytest.raises(ValueError, match="Original calibration bundle changed"):
            analyze_draft(store, bundle, draft, release, output)
        assert not output.exists()


@pytest.mark.parametrize("section", ["pair", "multi"])
@pytest.mark.parametrize("bad_reason", [None, False, 1, [], {}, "", " "])
def test_strict_import_does_not_turn_non_string_reasons_into_explanations(tmp_path, inputs, section, bad_reason):
    bundle, draft, release, output = inputs
    pairs, multi = read_rows(bundle / "blind-pairs.jsonl"), read_rows(bundle / "multi-turn.jsonl")
    for row in pairs:
        row.update(winner="A", reason="TEST human reason")
    for row in multi:
        row.update(accepted=True, reason="TEST human reason")
    (pairs if section == "pair" else multi)[0]["reason"] = bad_reason
    pair_file, multi_file = tmp_path / "pairs.jsonl", tmp_path / "multi.jsonl"
    write_rows(pair_file, pairs)
    write_rows(multi_file, multi)
    with Store(tmp_path / "store") as store:
        with pytest.raises(ValueError):
            import_calibration(store, bundle, pair_file, multi_file)
        assert not store.objects("calibration") and not store.objects("human_review")


def test_supplied_human_reasons_are_preserved_but_never_approve_expansion(tmp_path, inputs):
    bundle, draft, release, output = inputs
    data = json.loads(draft.read_text())
    for label in data["labels"].values():
        label["reason"] = "TEST real human text"
    write_json(draft, data)
    with Store(tmp_path / "store") as store:
        result = analyze_draft(store, bundle, draft, release, output)
        report = store.get("calibration_feedback", result["id"])
        assert report["reasons_complete"] and report["reasons_present"] == 4
        assert not report["approved_for_expansion"] and not approved_calibration(store)
        assert all(row["human_reason"] == "TEST real human text" for row in read_rows(output / "cases.jsonl"))


def test_wilson_intervals_handle_empty_perfect_and_symmetric_counts():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0) and 0 < high < 1
    other_low, other_high = wilson_interval(10, 10)
    assert other_high == pytest.approx(1) and other_low == pytest.approx(1 - high)
    low, high = wilson_interval(5, 10)
    assert (low + high) / 2 == pytest.approx(.5) and low < .5 < high
