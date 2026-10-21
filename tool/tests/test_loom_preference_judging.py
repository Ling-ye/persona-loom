from copy import deepcopy

import pytest
from test_loom_pipeline import record, setup

from persona_data.loom.preference_judging import evaluation_order, judge_with_preferences, preference_examples
from persona_data.loom.store import Store


def pool():
    target = record(2)
    target.id = "target"
    target.plan.group_ids = ["source:target"]
    target.plan.family = "target-family"
    pairs, mappings, human, sources = {}, {}, {}, {}
    for i, name in enumerate(("target", "good1", "good2", "validation", "same-source", "same-family", "tie")):
        source = record(2).model_dump(mode="json")
        source["id"] = name
        source["plan"].update(group_ids=["source:" + name], family=name)
        if name == "target":
            source = target.model_dump(mode="json")
        if name == "validation":
            source["plan"]["split"] = "validation"
        if name == "same-source":
            source["plan"]["group_ids"] = ["source:target"]
        if name == "same-family":
            source["plan"]["family"] = "target-family"
        sources[name] = source
        pairs[name] = {"id": name, "history": source["messages"][:-1], "A": name + " A", "B": name + " B"}
        mappings[name] = {"record_id": name}
        human[name] = {"human_winner": "tie" if name == "tie" else "A" if i % 2 else "B"}
    return target, pairs, mappings, human, sources


def test_examples_exclude_validation_target_sources_and_families_and_preserve_preferences():
    target, pairs, mapping, human, sources = pool()
    examples, receipts = preference_examples(target, pairs, mapping, human, sources)
    assert {row["id"] for row in examples} == {"good1", "good2"}
    assert [row["winner"] for row in examples] == ["A", "B"]
    for row in examples:
        assert row[row["winner"]] == pairs[row["id"]][human[row["id"]]["human_winner"]]
        assert "reason" not in row
    assert all(r["split"] == "train" and not set(r["group_ids"]) & set(target.plan.group_ids) for r in receipts)
    assert all(r["family"] != target.plan.family for r in receipts)
    assert (examples, receipts) == preference_examples(target, pairs, mapping, human, sources)
    changed = deepcopy(human)
    changed["target"]["human_winner"] = "neither"
    changed["validation"]["human_winner"] = "B"
    assert (examples, receipts) == preference_examples(target, pairs, mapping, changed, sources)


def test_no_examples_is_not_a_successful_calibration():
    target, pairs, mapping, human, sources = pool()
    for source in sources.values():
        source["plan"]["split"] = "validation"
    with pytest.raises(ValueError, match="No independent"):
        preference_examples(target, pairs, mapping, human, sources)


def test_evaluation_order_is_deterministic_and_never_reads_choices():
    target, pairs, mapping, human, sources = pool()
    order = evaluation_order(pairs, mapping, sources)
    assert order[0] == "validation" and set(order) == set(pairs) and len(order) == len(pairs)
    assert order == evaluation_order(pairs, mapping, sources)


def test_human_examples_do_not_replace_target_sources_or_supply_its_label(tmp_path):
    class Capture:
        def call(self, purpose, instruction, data, schema):
            self.data, self.purpose = data, purpose
            return schema(winner="B", reason="TEST machine interpretation"), "call", "prompt"
    target, pairs, mapping, human, sources = pool()
    target.plan.evidence_ids = ["e1"]
    target.plan.song_ids = ["s1"]
    examples, _ = preference_examples(target, pairs, mapping, human, sources)
    teacher = Capture()
    with Store(tmp_path) as store:
        setup(store)
        judge_with_preferences(store, teacher, target, pairs["target"], examples)
        assert teacher.data["A"] == "target A" and teacher.data["B"] == "target B"
        assert teacher.data["songs"][0]["full_text"] == "ああ"
        assert teacher.data["preference_examples"] == examples
        assert "winner" not in teacher.data and "human_winner" not in teacher.data
        assert teacher.purpose == "calibration_judge_human_preferences_v1"
