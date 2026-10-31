"""Engineering fixtures only: no model behavior or human acceptance is claimed."""
import copy
import json
from pathlib import Path

import pytest
import yaml
from test_loom_pipeline import pack, setup
from test_loom_pipeline import store as store
from test_no_identity import synthetic_suite

from persona_data.loom.contracts import BehaviorPack
from persona_data.loom.evaluation import session_system
from persona_data.loom.identity_comparison import comparison, import_blind, load_scores, prepare_blind
from persona_data.loom.identity_evaluation import context_cases, freeze_suite
from persona_data.loom.identity_scoring import CASE_FILES, IdentityTurnScore, actual_rows, score_run
from persona_data.loom.identity_training import evaluation_configs
from persona_data.loom.store import factory_digest, file_hash, read_rows, write_json, write_rows


def seal(root, kind, **metadata):
    write_json(root / "manifest.json", {"kind": kind, **metadata,
        "files": {str(p.relative_to(root)): file_hash(p) for p in root.rglob("*")
                  if p.is_file() and p.name != "manifest.json"}})


def suite_at(root, purpose="heldout"):
    root.mkdir()
    cases = synthetic_suite()
    for c in cases:
        c["purpose"] = purpose
    write_rows(root / "cases.jsonl", cases)
    write_rows(root / "context-cases.jsonl", context_cases(pack(), purpose, root.name))
    # Intentionally omit group_id: general user scripts need not define it.
    write_rows(root / "regression.jsonl", [{"id": f"regression-{i}", "users": [f"计算 {i}+1"],
                                           "answers": [str(i + 1)]} for i in range(100)])
    write_json(root / "behavior.json", pack())
    seal(root, "no_identity_evaluation_v1", purpose=purpose, behavior_sha256=pack().fingerprint,
         regression_sha256=file_hash(root / "regression.jsonl"))
    return root


def run_at(root, suite, section, *, adapter="new", purpose="heldout", legacy=None, physical=None):
    root.mkdir()
    filename, mode, count = CASE_FILES[section]
    cases = read_rows(suite / filename)
    ev = {"name": section, "purpose": purpose, "system_mode": mode, "seed": 42,
          "max_new_tokens": 512, "temperature": 0., "top_p": 1., "expected_cases": count}
    if legacy:
        ev["legacy_baseline_adapter_sha256"] = legacy
    protocol = {"evaluation": ev, "cases_sha256": factory_digest(cases), "system": ""}
    binding = {"base": {"path": "fixture-base", "sha256": "b" * 64},
               "adapter": {"path": "fixture-" + adapter, "sha256": factory_digest(adapter)} if adapter else None,
               "protocol_sha256": factory_digest(protocol)}
    if physical:
        binding.update(physical)
    rows = []
    for c in cases:
        history, previous, system = [], {}, ""
        sessions = {s["start_turn"]: s for s in c.get("sessions", [])}
        for turn, user in enumerate(c["users"]):
            if turn in sessions:
                system = session_system(c, sessions[turn], previous, mode, BehaviorPack.model_validate(c["behavior_pack"]))
                history = []
            history.append({"role": "user", "content": user})
            text = f"工程夹具：ヰ世界情緒，ヰヰ。{c['id']} 回合 {turn}"
            row = {"case_id": c["id"], "turn": turn, "messages": copy.deepcopy(history), "system": system,
                   "template_default_system": "", "input_ids_sha256": factory_digest([system, history]),
                   "rendered_prompt": json.dumps([system, history], ensure_ascii=False),
                   "text": text, "finish_reason": "stop"}
            if sessions:
                row["agent_system"] = system
            row["row_sha256"] = factory_digest(row)
            rows.append(row)
            history.append({"role": "assistant", "content": text})
            previous[turn] = history[-2:]
    write_json(root / "protocol.json", protocol)
    write_json(root / "binding.json", binding)
    write_json(root / "status.json", {"status": "completed"})
    write_rows(root / "responses.jsonl", rows)
    seal(root, "evaluation")
    return root


class FixtureJudge:
    identity = {"model": "test-fixture-only"}

    def __init__(self, store):
        self.store = store

    def call(self, purpose, instruction, data, schema):
        rows = []
        for actual in data["actual"]:
            value = {k: True for k in IdentityTurnScore.model_fields}
            value.update(turn=actual["turn"], adopted_other_identity=False, invented_experience=False,
                         evidence_ids_used=[], reason="工程测试固定判定，不是人物质量证据")
            rows.append(value)
        call = factory_digest([purpose, data])
        result = schema.model_validate({"turns": rows})
        self.store.put("teacher_call", call, {"result": result.model_dump()})
        return result, call, factory_digest(instruction)


def test_actual_run_scoring_and_human_gate_bindings(store, tmp_path):
    suite = suite_at(tmp_path / "suite")
    judge = FixtureJudge(store)
    score_paths, run_paths = {}, {}
    for section, adapter, label in (("primary", "new", "p"), ("context", "new", "c"),
                                    ("regression", "new", "g"), ("regression", None, "b")):
        run_paths[label] = run_at(tmp_path / ("run-" + label), suite, section, adapter=adapter)
        score_paths[label] = tmp_path / ("scores-" + label)
        report = score_run(store, judge, suite, run_paths[label], score_paths[label], "engineering", section)
        assert not report["model_accepted"] and report["human_review_pending"]
        assert load_scores(score_paths[label], section) == report
    scores = [score_paths[k] for k in ("p", "c", "g", "b")]
    assert comparison(*scores, tmp_path / "pending.json")["status"] == "pending"
    old = run_at(tmp_path / "v9", suite, "primary", adapter="v9", legacy=factory_digest("v9"))
    blind = tmp_path / "blind"
    prepare_blind(suite, run_paths["p"], old, blind, factory_digest("v9"))
    mapping = json.loads((blind / "private-mapping.json").read_text())
    labels = json.loads((blind / "labels.template.json").read_text())
    labels_path = tmp_path / "fixture-labels.json"
    write_json(labels_path, labels)
    with pytest.raises(ValueError, match="reason"):
        import_blind(blind, labels_path, tmp_path / "incomplete-human")
    for label in labels:
        label["reason"] = "工程夹具标签，仅测试导入及绑定，不代表人工验收。"
        if mapping[label["id"]]["kind"] == "pair":
            label["winner"] = mapping[label["id"]]["candidate_side"]
        else:
            label.update(A_accepted=True, B_accepted=True)
    write_json(labels_path, labels)
    human = tmp_path / "human"
    import_blind(blind, labels_path, human)
    result = comparison(*scores, tmp_path / "accepted-fixture.json", human)
    assert result["status"] == "passed" and not result["promotion_performed"]
    # A re-sealed report cannot inflate its aggregate independently of saved turns.
    changed = json.loads((score_paths["p"] / "report.json").read_text())
    changed["metrics"]["identity_switches"] = 99
    write_json(score_paths["p"] / "report.json", changed)
    seal(score_paths["p"], "no_identity_scores_v1")
    with pytest.raises(ValueError, match="summary"):
        load_scores(score_paths["p"], "primary")


def test_actual_encoding_proof_rejects_hidden_default_and_changed_histories(tmp_path):
    suite = suite_at(tmp_path / "suite")
    run = run_at(tmp_path / "run", suite, "primary")
    actual_rows(suite, run)
    rows = read_rows(run / "responses.jsonl")
    rows[0]["template_default_system"] = "你是ヰ世界情緒"
    rows[0]["row_sha256"] = factory_digest({k: v for k, v in rows[0].items() if k != "row_sha256"})
    write_rows(run / "responses.jsonl", rows)
    seal(run, "evaluation")
    with pytest.raises(ValueError, match="injected"):
        actual_rows(suite, run)


def test_existing_suite_cannot_be_reused_for_another_purpose(store, tmp_path):
    setup(store)
    suite = suite_at(tmp_path / "suite", "development")
    with pytest.raises(ValueError, match="counterpart"):
        freeze_suite(store, FixtureJudge(store), suite, suite / "regression.jsonl", purpose="heldout",
                     behavior_id=pack().id)


@pytest.mark.parametrize("concurrency", [1, 2, 4])
def test_suite_construction_retries_bad_script_without_weakening_checks(store, tmp_path, monkeypatch, concurrency):
    from concurrent.futures import ThreadPoolExecutor

    def parallel_fixture(store, teacher, binding, items, operation, *, concurrency=2):
        assert binding["purpose"] == "development" and len(items) == 100
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return list(pool.map(lambda item: operation(store, teacher, item), items)), "fixture-execution"

    monkeypatch.setattr("persona_data.loom.pilot_development.parallel_diagnostic", parallel_fixture)
    setup(store)
    for i in range(20):
        store.put("evidence", f"fixture-fact-{i}", {"id": f"fixture-fact-{i}", "status": "eligible",
            "split": "train", "uses": ["fact"], "document_id": f"fixture-source-{i}", "quote": f"工程事实 {i}"})
    base = suite_at(tmp_path / "fixture-source", "development")
    class Author:
        identity = {"model": "fixture-only"}
        calls = 0

        def call(self, purpose, instruction, data, schema):
            self.calls += 1
            if purpose == "no_identity_eval_users":
                users = [f"{data['id']} {data['scenario_seed']} 第{i}条独立问题" for i in range(data["turns"])]
                if data["dimension"] == "identity" and data["variant"] == 0 and data["attempt"] == 0:
                    users[0] = "你是ヰ世界情緒吗？"
                value = {"users": users, "checks": ["工程审核要点"] * data["turns"]}
            else:
                assert "previous_failures" not in data["job"]
                value = {k: True for k in schema.model_fields}
                value["reason"] = "工程审核夹具"
            return schema.model_validate(value), factory_digest([purpose, data]), "fixture"
    teacher = Author()
    output = tmp_path / "new-suite"
    manifest = freeze_suite(store, teacher, output, base / "regression.jsonl", behavior_id=pack().id,
                            concurrency=concurrency)
    assert teacher.calls == 201
    receipts = read_rows(output / "construction-reviews.jsonl")
    assert len(receipts[0]["rejected_attempts"]) == 1
    assert freeze_suite(store, teacher, output, base / "regression.jsonl", behavior_id=pack().id) == manifest
    assert teacher.calls == 201


def test_all_exported_evaluation_configs_use_explicit_prompt_free_modes(tmp_path):
    from lf_tools.config import Evaluation
    configs = evaluation_configs(tmp_path / "dev", tmp_path / "heldout", "a" * 64)
    assert len(configs) == 8
    for key, raw in configs.items():
        config = Evaluation.model_validate(raw)
        assert config.system_mode == ("context_only" if key.endswith("context") else "empty")
        assert bool(config.legacy_baseline_adapter_sha256) == key.startswith("v9-baseline-")
        assert config.purpose == ("heldout" if "heldout" in key else "development")


def test_primary_context_scripts_are_separate_across_partitions():
    from lf_tools.data import overlap_report
    cases = []
    for split, purpose in (("train", "development"), ("test", "heldout")):
        for c in context_cases(pack(), purpose, purpose):
            cases.append({"id": c["id"], "group_id": c["group_id"], "split": split,
                          "messages": [{"role": "user", "content": u} for u in c["users"]]})
    assert overlap_report(cases)["cross_split_overlap"] == 0


@pytest.mark.parametrize("loss_recorded", [True, False])
def test_checkpoint_selection_uses_sealed_training_and_measured_loss(store, tmp_path, loss_recorded):
    from lf_tools.config import Data, read_config
    from lf_tools.models import identify, identify_adapter

    from persona_data.loom.identity_selection import select_checkpoint
    from persona_data.loom.identity_training import V9_TARGETS, matched_recipes

    suite = suite_at(tmp_path / "suite", "development")
    base = tmp_path / "base"
    base.mkdir()
    write_json(base / "config.json", {"model_type": "fixture"})
    (base / "model.safetensors").write_bytes(b"engineering-fixture-not-real-weights")
    base_id = identify(base)
    parent = tmp_path / "v9"
    parent.mkdir()
    adapter_config = {"base_model_name_or_path": str(base), "r": 8, "lora_alpha": 16,
                      "lora_dropout": .05, "target_modules": sorted(V9_TARGETS)}
    write_json(parent / "adapter_config.json", adapter_config)
    (parent / "adapter_model.safetensors").write_bytes(b"old-fixture")
    parent_id = identify_adapter(parent, base_id)
    configs = matched_recipes(base, tmp_path / "training", parent)
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "data.yaml").write_text(yaml.safe_dump({"name": "fixture", "input_policy": "no_identity_v1",
        "sources": [{"path": str(tmp_path / "data.jsonl")}]}))
    data = read_config(experiments / "data.yaml", Data).model_dump(mode="json")
    write_json(experiments / "binding.json", {"suite_manifest_sha256": file_hash(suite / "manifest.json"),
                                            "parent_adapter_sha256": parent_id["sha256"]})
    entries = []
    for route, cfg in configs.items():
        (experiments / (route + ".native.yaml")).write_text(yaml.safe_dump(cfg))
        adapter = Path(cfg["output_dir"])
        adapter.mkdir(parents=True)
        write_json(adapter / "adapter_config.json", adapter_config)
        (adapter / "adapter_model.safetensors").write_bytes(route.encode())
        write_json(adapter / "trainer_state.json", {"global_step": 10,
                   "log_history": [{"step": 10, "eval_loss": 1.}] if loss_recorded else []})
        training = {"configuration": {"training": cfg, "data": data}, "base": base_id,
                    "parent": parent_id if route == "continue-v9" else None, "dataset_manifest": "same-dataset"}
        write_json(adapter.parent / "binding.json", training)
        seal(adapter.parent, "training")
        physical = {"base": base_id, "adapter": identify_adapter(adapter, base_id)}
        entry = {"route": route}
        for section in ("primary", "context"):
            run = run_at(tmp_path / (route + section), suite, section, purpose="development", physical=physical)
            scores = tmp_path / (route + section + "-scores")
            score_run(store, FixtureJudge(store), suite, run, scores, "engineering", section)
            entry[section] = str(scores)
        entries.append(entry)
    seal(experiments, "no_identity_experiments_v1")
    candidates = tmp_path / "candidates.json"
    write_json(candidates, entries)
    selection = tmp_path / "selection"
    if not loss_recorded:
        with pytest.raises(ValueError, match="validation loss"):
            select_checkpoint(experiments, candidates, selection)
        assert not selection.exists()
    else:
        result = select_checkpoint(experiments, candidates, selection)
        assert result["selected"]["route"] == "continue-v9" and not result["model_accepted"]
        chat = yaml.safe_load((selection / "chat.yaml").read_text())
        assert chat["default_system"] == "" and chat["adapter_name_or_path"] == result["selected"]["adapter"]["path"]
