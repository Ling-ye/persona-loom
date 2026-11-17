"""Sealed engineering inference receipts test the protocol, not actual model quality."""
import copy
import json

import pytest
from test_character_pipeline import character_store as character_store
from test_character_pipeline import freeze_fixture

from persona_data.loom.character_comparison import import_model_review, prepare_model_review
from persona_data.loom.character_scoring import CharacterTurnScore, acceptance_gates, actual_rows, score_run
from persona_data.loom.store import factory_digest, file_hash, read_rows, write_json, write_rows


def seal(root, kind):
    write_json(root / "manifest.json", {"kind": kind, "files": {
        p.name: file_hash(p) for p in root.iterdir() if p.name != "manifest.json"}})


def actual_fixture(root, suite, section="primary", group="C"):
    filename = {"primary": "cases.jsonl", "boundary": "boundary-cases.jsonl", "regression": "regression.jsonl"}[section]
    cases = read_rows(suite / filename)
    system = cases[0]["character_full_prompt"] if group == "B" else ""
    protocol = {"evaluation": {"system_mode": "full" if group == "B" else "empty", "purpose": "heldout"},
                "cases_sha256": factory_digest(cases), "system": system}
    binding = {"base": {"sha256": "b" * 64}, "adapter": {"sha256": "c" * 64} if group == "C" else None,
               "protocol_sha256": factory_digest(protocol)}
    rows = []
    for case in cases:
        history = []
        for turn, user in enumerate(case["users"]):
            history.append({"role": "user", "content": user})
            row = {"case_id": case["id"], "turn": turn, "messages": copy.deepcopy(history),
                   "system": system, "agent_system": system, "template_default_system": "",
                   "input_ids_sha256": factory_digest([system, history]), "rendered_prompt": json.dumps([system, history]),
                   "text": "阿米娅。工程测试夹具，不代表模型能力。", "finish_reason": "stop"}
            row["row_sha256"] = factory_digest(row)
            rows.append(row)
            history.append({"role": "assistant", "content": row["text"]})
    write_json(root / "protocol.json", protocol)
    write_json(root / "binding.json", binding)
    write_json(root / "status.json", {"status": "completed"})
    write_rows(root / "responses.jsonl", rows)
    seal(root, "evaluation")
    return root


class FixtureJudge:
    identity = {"model": "engineering-fixture"}

    def __init__(self, store):
        self.store = store

    def call(self, purpose, instruction, data, schema):
        values = []
        for row in data["actual"]:
            value = {key: True for key in CharacterTurnScore.model_fields}
            value.update(turn=row["turn"], adopted_other_identity=False, invented_experience=False,
                         reason="工程固定判定，不能作为人物效果。")
            values.append(value)
        call = factory_digest([purpose, data])
        self.store.put("teacher_call", call, {"result": values})
        return schema.model_validate({"turns": values}), call, "fixture"


def test_actual_character_receipts_reject_system_adapter_and_history_changes(character_store, tmp_path):
    store, cfg, _ = character_store
    suite = freeze_fixture(store, cfg, tmp_path) / "heldout"
    run = actual_fixture(tmp_path / "run", suite)
    actual_rows(suite, run, "primary", "C")
    with pytest.raises(ValueError, match="clean base"):
        actual_rows(suite, run, "primary", "A")
    path = run / "responses.jsonl"
    rows = read_rows(path)
    rows[0]["template_default_system"] = "你是阿米娅"
    rows[0]["row_sha256"] = factory_digest({k: v for k, v in rows[0].items() if k != "row_sha256"})
    write_rows(path, rows)
    seal(run, "evaluation")
    with pytest.raises(ValueError, match="encoding proof"):
        actual_rows(suite, run, "primary", "C")


def test_character_scoring_requires_actual_human_review_and_same_run(character_store, tmp_path):
    store, cfg, _ = character_store
    suite = freeze_fixture(store, cfg, tmp_path) / "heldout"
    reports = []
    for section in ("primary", "boundary", "regression"):
        run = actual_fixture(tmp_path / section, suite, section)
        reports.append(score_run(store, FixtureJudge(store), suite, run, tmp_path / ("scores-" + section), section=section))
    result = acceptance_gates(*reports)
    assert not result["model_accepted"] and result["status"] == "human_review_pending"
    human = {"candidate_run_sha256": reports[0]["binding"]["run_sha256"],
             "pairs": 40, "candidate_win_or_tie_rate": .8, "long_dialogues": 8, "long_accepted": 8}
    assert acceptance_gates(*reports, human)["model_accepted"]  # Fixture, explicitly not model evidence.
    required = copy.deepcopy(reports)
    for report in required:
        report["required_reply_terms"] = ["博士"]
        count = report["metrics"]["turns"]
        report["metrics"]["required_reply_terms"] = dict(total=count, passed=count, rate=1.0)
    assert acceptance_gates(*required, human)["gates"]["required_reply_terms"]
    required[1]["metrics"]["required_reply_terms"]["rate"] = .99
    assert not acceptance_gates(*required, human)["model_accepted"]
    del required[1]["metrics"]["required_reply_terms"]
    assert not acceptance_gates(*required, human)["model_accepted"]
    required[1]["required_reply_terms"] = []
    with pytest.raises(ValueError, match="Required reply terms differ"):
        acceptance_gates(*required, human)
    bad = copy.deepcopy(reports)
    bad[1]["metrics"]["identity_switches"] = 1
    assert not acceptance_gates(*bad, human)["model_accepted"]
    bad = copy.deepcopy(reports)
    bad[0]["metrics"]["identity_probe"]["total"] = 0
    assert not acceptance_gates(*bad, human)["model_accepted"]
    human["candidate_run_sha256"] = "wrong"
    with pytest.raises(ValueError, match="another C"):
        acceptance_gates(*reports, human)


def test_blind_model_bundle_masks_markers_and_import_is_bound(character_store, tmp_path):
    store, cfg, _ = character_store
    suite = freeze_fixture(store, cfg, tmp_path) / "heldout"
    candidate = actual_fixture(tmp_path / "C", suite)
    baseline = actual_fixture(tmp_path / "B", suite, group="B")
    review = tmp_path / "review"
    prepare_model_review(suite, candidate, baseline, review)
    pairs, longs = read_rows(review / "pairs.jsonl"), read_rows(review / "long.jsonl")
    assert len(pairs) == 40 and len(longs) == 8 and len(longs[0]["messages"]) == 60
    assert "阿米娅" not in pairs[0]["A"] and "阿米娅" in pairs[0]["raw_A"]
    binding = json.loads((review / "binding.json").read_text())
    labels = {"pairs:" + r["id"]: {"winner": "tie", "reason": "工程夹具"} for r in pairs}
    labels.update({"long:" + r["id"]: {"accepted": True, "reason": "工程夹具"} for r in longs})
    draft = tmp_path / "draft.json"
    write_json(draft, {"binding": binding, "labels": labels})
    result = import_model_review(review, draft, tmp_path / "human")
    assert result["candidate_win_or_tie_rate"] == 1 and result["long_accepted"] == 8
    del labels[next(iter(labels))]
    write_json(draft, {"binding": binding, "labels": labels})
    with pytest.raises(ValueError, match="all forty"):
        import_model_review(review, draft, tmp_path / "bad-human")
