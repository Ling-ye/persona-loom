import json
from collections import Counter

import pytest

from persona_loom.contracts import RunSpec
from persona_loom.curriculum import build_blueprint, design_slot


def spec(**kwargs):
    return RunSpec(character="星灯", aliases=["小灯"], model="base", **kwargs)


def span(split, suffix, uses, topic=""):
    return {"id": f"{split}-{suffix}", "status": "eligible", "split": split, "source_type": "official",
            "group_ids": [f"source-{split}"], "source_sha256": f"sha-{split}", "quote": f"原句{suffix}",
            "start": 0, "end": len(f"原句{suffix}"), "document_id": f"doc-{split}",
            "attribution": "character_dialogue", "speaker": "小灯", "uses": uses, "fact_topic": topic,
            "canon": {"knowledge_status": "experienced"}, "context_before": "用户刚刚说明自己哪里不安。"}


def sources():
    evidence = []
    for split in ["train", "validation", "test"]:
        evidence.extend([
            span(split, "name", ["fact"], "身份职责"), span(split, "team", ["fact"], "人物关系"),
            span(split, "voice", ["expression", "reaction"]),
        ])
    return {"character": {"name": "星灯", "aliases": ["小灯"]}, "ready": True, "evidence": evidence}


def test_no_corpus_names_missing_material_for_each_partition_and_forbids_generation():
    design = build_blueprint({}, spec())
    assert not design["ready"]
    for split in ("train", "validation", "test"):
        blocking = [gap for gap in design["gaps"] if gap["split"] == split and gap["blocking"]]
        assert {gap["competency"] for gap in blocking} == {"voice", "fact"}
        assert all(gap["needed_source"] and gap["reason"] for gap in blocking)
        assert not design["splits"][split]["eligible_competencies"]
    with pytest.raises(ValueError, match="阻断"):
        design_slot(design, "train", 0)


def test_scope_attribution_and_context_determine_what_can_be_taught():
    report = sources()
    report["character"]["canon_cutoff_chapter"] = 8
    rows = report["evidence"]
    rows[0]["canon"]["knowledge_status"] = "inferred"
    rows[1]["fact_topic"] = "经历"
    rows[2]["context_before"] = ""
    rows.append({**rows[2], "id": "wrong-actor", "speaker": "旁人", "context_before": "刚受惊。"})
    rows.append({**rows[2], "id": "wrong-attribution", "attribution": "third_party"})
    rows.append({**rows[1], "id": "forum", "source_type": "community", "fact_topic": "身份职责"})
    rows.append({**rows[1], "id": "conflict", "fact_topic": "人物关系"})
    rows.append({**rows[1], "id": "future", "canon": {"chapter": 9, "knowledge_status": "experienced"}})
    rows.append({**rows[1], "id": "cannot-locate", "end": 0})
    report["conflicts"] = [{"evidence_ids": ["conflict"]}]
    blueprint = build_blueprint(report, spec())
    assert blueprint["ready"]
    split = blueprint["splits"]["train"]
    assert split["evidence_pools"]["voice"] == ["train-voice"]
    assert split["evidence_pools"]["fact"] == ["train-team"]
    assert split["inventory"]["reaction"] == 0
    assert set(split["eligible_competencies"]).isdisjoint({"relationship", "identity", "situated_reaction"})
    gap = next(g for g in blueprint["gaps"] if g["split"] == "train" and g["competency"] == "relationship")
    assert not gap["blocking"] and "双方" in gap["needed_source"]
    count = next(g for g in blueprint["gaps"] if g["split"] == "train" and g["competency"] == "anchor_reuse")
    assert "200 次" in count["reason"] and "1 条" in count["reason"]


@pytest.mark.parametrize("overlap", ["group_ids", "source_sha256"])
def test_source_overlap_is_a_blocker_even_with_different_ids(overlap):
    report = sources()
    report["evidence"][3][overlap] = report["evidence"][0][overlap]
    design = build_blueprint(report, spec())
    assert not design["ready"] and any(g["competency"] == "partition_integrity" for g in design["gaps"])


def test_competencies_have_distinct_questions_rubrics_and_feasible_turn_counts():
    blueprint = build_blueprint(sources(), spec(train_count=24, validation_count=12, pilot_count=12))
    assert blueprint["ready"]
    reloaded = json.loads(json.dumps(blueprint))
    for split, target in (("train", 24), ("validation", 12)):
        slots = [design_slot(reloaded, split, i) for i in range(target)]
        assert slots[:12] == [design_slot(blueprint, split, i) for i in range(12)]
        assert Counter(s["competency"] for s in slots) == blueprint["splits"][split]["planned_counts"]
        assert {s["competency"] for s in slots} == set(blueprint["competencies"])
        assert all(len(s["success_criteria"]) >= 2 and all(e.startswith(split) for e in s["evidence_ids"]) for s in slots)
        assert all(s["turns"] >= 3 for s in slots if s["competency"] == "conversation_memory")
        assert all(s["primary_fact_id"] == f"{split}-team" for s in slots if s["competency"] == "relationship")
        assert all(s["primary_fact_id"] == f"{split}-name" for s in slots if s["competency"] == "identity")
        assert all(s["primary_fact_id"] is None for s in slots if s["competency"] == "voice_transfer")
    assert design_slot(blueprint, "train", 0)["question_form"] != design_slot(blueprint, "validation", 0)["question_form"]
    with pytest.raises(ValueError, match="范围"):
        design_slot(blueprint, "test", 0)


def test_default_target_diversifies_substantive_situations_and_user_intents():
    blueprint = build_blueprint(sources(), spec())
    train = [design_slot(blueprint, "train", i) for i in range(200)]
    validation = [design_slot(blueprint, "validation", i) for i in range(40)]
    assert len({s["question_form"] for s in train}) == 200
    # Strip the separate communicative constraint: variation cannot depend
    # solely on altering the length or the format of an otherwise identical question.
    def situations(slots):
        return {s["question_form"].split(" 本题的交流约束：")[0] for s in slots}
    assert len(situations(train)) >= 64
    assert situations(train).isdisjoint(situations(validation))
    for key in blueprint["competencies"]:
        assert len(situations([s for s in train if s["competency"] == key])) >= 6


@pytest.mark.parametrize("target,n_required", [(1, 1), (12, 1), (12, 12), (13, 6), (31, 8)])
def test_known_fact_exposure_reserves_actual_knowledge_questions_only(target, n_required):
    report = sources()
    required = [f"train-extra{i}" for i in range(n_required)]
    report["evidence"].extend(span("train", f"extra{i}", ["fact"]) for i in range(n_required))
    bp = build_blueprint(report, spec(train_count=target))
    slots = [design_slot(bp, "train", i, required_facts=required) for i in range(target)]
    assert set(required) <= {s["primary_fact_id"] for s in slots if s["category"] == "knowledge"}
    assert all(s["primary_fact_id"] in s["evidence_ids"] for s in slots if s["category"] == "knowledge")
    with pytest.raises(ValueError, match="可用训练分区"):
        design_slot(bp, "train", 0, required_facts=["test-team"])
    assert all(e.startswith("validation") for e in design_slot(bp, "validation", 0, required_facts=required)["evidence_ids"])


def test_shared_fact_is_used_in_a_transfer_task_with_only_a_compatible_neighbor():
    report = sources()
    primary = report["evidence"][0]
    primary["canon"]["scene_id"] = "interview"
    primary["canon"]["branch_id"] = "main"
    for start, suffix in ((1, "overlap"), (110, "far"), (30, "near"), (11, "wrong-scene"),
                          (10, "wrong-branch"), (9, "duplicate"), (12, "other-doc"), (8, "heldout")):
        row = {**primary, "id": suffix, "start": start, "end": start + 2, "quote": suffix[:2],
               "canon": dict(primary["canon"])}
        if suffix == "wrong-scene":
            row["canon"]["scene_id"] = "epilogue"
        if suffix == "wrong-branch":
            row["canon"]["branch_id"] = "alternative"
        if suffix == "duplicate":
            row.update(quote=primary["quote"], end=start + len(primary["quote"]))
        if suffix == "other-doc":
            row["document_id"] = "another"
        if suffix == "heldout":
            row.update(split="test", group_ids=["source-test"], source_sha256="sha-test")
        report["evidence"].append(row)
    bp = build_blueprint(report, spec(train_count=1))
    slot = design_slot(bp, "train", 0, required_facts=[primary["id"]])
    assert slot["evidence_ids"] == [primary["id"], "train-voice", "near"]
    assert "因果" in slot["brief"] and "交付物" in slot["brief"]
    assert "仅报出记忆值不足以解题" in slot["success_criteria"][-1]
    assert "heldout" not in json.dumps(slot)
    assert "fact_neighbors" not in bp["splits"]["test"]
    report["evidence"].reverse()
    assert design_slot(build_blueprint(report, spec(train_count=1)), "train", 0,
                       required_facts=[primary["id"]]) == slot


def test_old_frozen_slot_and_single_facet_do_not_acquire_a_made_up_second_fact():
    bp = build_blueprint(sources(), spec(train_count=1))
    # Both fact annotations overlap in this fixture; neither is a separate facet.
    assert bp["splits"]["train"]["fact_neighbors"] == {}
    slot = design_slot(bp, "train", 0, required_facts=["train-team"])
    assert slot["evidence_ids"] == ["train-team", "train-voice"]
    assert "交付物" in slot["brief"]
    del bp["transfer_forms"]
    del bp["splits"]["train"]["fact_neighbors"]
    old = design_slot(bp, "train", 0, required_facts=["train-team"])
    assert old["evidence_ids"] == slot["evidence_ids"]
    assert old["brief"] == bp["competencies"]["grounded_knowledge"]["brief"]
    assert old["question_form"] != slot["question_form"]
