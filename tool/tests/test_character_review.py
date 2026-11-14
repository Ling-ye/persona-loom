"""Human review gating and isolated role workspaces, using synthetic fixtures only."""
import copy
import json

import pytest
import yaml
from test_character_pipeline import CONFIGS, fixture_config
from test_character_pipeline import character_store as character_store

from persona_data.loom.character import character_for, full_role_card, reviewable_plans
from persona_data.loom.character_prepare import prepare_character
from persona_data.loom.character_review import import_samples, sample_bundle
from persona_data.loom.contracts import BehaviorPack, Recipe
from persona_data.loom.pilot import quota_slots
from persona_data.loom.store import Store, read_rows, write_json


def review_fixture(store, cfg, root):
    raw = yaml.safe_load((CONFIGS / "amiya-ep08.recipe.yaml").read_text(encoding="utf-8"))
    raw.update(character_id=cfg["character"]["id"], behavior_id=cfg["character"]["behavior_id"])
    recipe = Recipe.model_validate(raw)
    slots = quota_slots(recipe)
    evidence = store.objects("evidence")[0]["id"]
    for slot in slots[:12]:
        record = {"id": slot["id"] + "-record", "plan": {"id": slot["id"],
                  "category": slot["category"], "evidence_ids": [evidence]},
                  "messages": [{"role": "user", "content": "工程夹具"},
                               {"role": "assistant", "content": "不代表实际角色表现。"}]}
        store.put("accepted", slot["id"], record)
        store.put("turn_review", record["id"], {"fixture_only": True})
    output = root / "samples"
    sample_bundle(store, recipe, output)
    rows = read_rows(output / "samples.jsonl")
    draft = {"binding": json.loads((output / "binding.json").read_text()),
             "labels": {"samples:" + r["id"]: {"accepted": True, "reason": "Fixture approval only"}
                        for r in rows}}
    plans = [type("P", (), {"id": s["id"]})() for s in slots]
    return recipe, output, draft, plans


def test_complete_bound_human_review_unlocks_expansion(character_store, tmp_path):
    store, cfg, _ = character_store
    recipe, bundle, draft, plans = review_fixture(store, cfg, tmp_path)
    assert len(reviewable_plans(store, recipe, plans)) == 12
    path = tmp_path / "draft.json"
    write_json(path, draft)
    result = import_samples(store, recipe, bundle, path)
    assert result["approved"] and result["samples"] == 12
    assert len(reviewable_plans(store, recipe, plans)) == 360


@pytest.mark.parametrize("problem", ["missing", "different_binding", "no_reason", "numeric_decision"])
def test_invalid_human_review_never_unlocks_expansion(character_store, tmp_path, problem):
    store, cfg, _ = character_store
    recipe, bundle, draft, plans = review_fixture(store, cfg, tmp_path)
    key = next(iter(draft["labels"]))
    if problem == "missing":
        del draft["labels"][key]
    elif problem == "different_binding":
        draft["binding"]["character_id"] = "another-character"
    elif problem == "no_reason":
        draft["labels"][key]["reason"] = " "
    else:
        draft["labels"][key]["accepted"] = 1
    path = tmp_path / "draft.json"
    write_json(path, draft)
    with pytest.raises(ValueError):
        import_samples(store, recipe, bundle, path)
    assert len(reviewable_plans(store, recipe, plans)) == 12


def test_one_rejected_sample_keeps_expansion_closed(character_store, tmp_path):
    store, cfg, _ = character_store
    recipe, bundle, draft, plans = review_fixture(store, cfg, tmp_path)
    next(iter(draft["labels"].values()))["accepted"] = False
    path = tmp_path / "draft.json"
    write_json(path, draft)
    assert not import_samples(store, recipe, bundle, path)["approved"]
    assert len(reviewable_plans(store, recipe, plans)) == 12


def test_two_roles_in_sequence_keep_sources_cards_and_behavior_isolated(tmp_path):
    results = []
    for name, key in (("阿米娅", "amiya"), ("凯尔希", "kaltsit")):
        config, cfg = fixture_config(tmp_path, name, key)
        with Store(tmp_path / (key + "-workspace")) as store:
            prepare_character(store, config)
            pack = character_for(store, character_id=cfg["character"]["id"])
            behavior = BehaviorPack.model_validate(store.get("behavior", pack.behavior_id))
            assert character_for(store, behavior).name == name
            assert all(e["canon"]["character_id"] == key and e["speaker"] == name
                       for e in store.objects("evidence"))
            results.append((full_role_card(store, pack), copy.deepcopy(behavior)))
    assert "凯尔希" not in results[0][0] and "阿米娅" not in results[1][0]
    with Store(tmp_path / "kaltsit-workspace") as store:
        with pytest.raises(ValueError):
            character_for(store, results[0][1])
