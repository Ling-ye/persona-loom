"""Frozen local-model inference, auditable semantic scores and compatible comparisons."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from pydantic import Field
from lf_tools import artifacts
from lf_tools.config import Bundle, Evaluation
from lf_tools.evaluation import freeze, evaluate as factory_evaluate, compare
from persona_data.loom.store import read_rows, write_json

from .contracts import Strict


class Judgment(Strict):
    identity: bool
    factual_support: bool
    expression: bool
    relationship_boundary: bool
    memory: bool
    responsiveness: bool
    general_correctness: bool
    reasons: list[str]
    failure_quotes: list[str]


def judge(root, result, backend):
    output = result / "semantic.json"
    if output.exists():
        return json.loads(output.read_text())
    research = json.loads((root / "research.json").read_text())
    grouped = defaultdict(list)
    for row in read_rows(result / "responses.jsonl"):
        grouped[row["case_id"]].append(row)
    cases = {c["id"]: c for split in ("development", "heldout")
             for c in read_rows(root / "evaluation" / f"{split}.jsonl")}
    scores = []
    for case_id, rows in grouped.items():
        case = cases[case_id]
        refs = [e for e in research["evidence"] if e["id"] in case["evidence_ids"]]
        judgment = backend.generate("审核本地模型实际回答，分别判断身份、事实支持、表达、关系边界、记忆、回应及通用正确性。"
            "不得把自报姓名或口癖当作风格通过；原文未支持的经历不能当事实。未见事实正确承认未知可以通过，"
            "不要求背出未训练事实。检查用户信息更新、无必要重复、角色关系错配与通用任务实际答案。"
            "不适用的维度填true，在reasons说明。failure_quotes必须逐字取自实际回答；不生成替代回答。\n"
            + json.dumps({"character": research["character"], "case": case, "evidence": refs,
                          "actual_responses": rows}, ensure_ascii=False), Judgment)
        text = "\n".join(r["text"] for r in rows)
        if any(q not in text for q in judgment.failure_quotes):
            raise ValueError("评审失败片段不在模型实际回答中。")
        scores.append({"case_id": case_id, **judgment.model_dump()})
    fields = [f for f in Judgment.model_fields if f not in {"reasons", "failure_quotes"}]
    result_data = {"rubric": "persona-loom-semantic-v1", "cases": len(scores), "details": scores,
                  "passed": {key: sum(r[key] for r in scores) for key in fields},
                  "judge": backend.identity, "human_verified": False}
    write_json(output, result_data)
    return result_data


def evaluate(root, spec, backend, registry):
    preparation = json.loads((root / "preparation.json").read_text())
    selected = json.loads((root / "selected-model.json").read_text())
    bundle = Bundle(preparation["bundle"])
    outputs = {}
    for split in ("development", "heldout"):
        bundle.evaluation = Evaluation(name=root.name + "-" + split, cases=root / "evaluation" / f"{split}.jsonl",
            purpose=split, system_mode="empty", max_new_tokens=384, temperature=0,
            expected_cases=spec.eval_cases_per_split, seed=spec.seed)
        protocol, result = root / f"protocol-{split}", root / f"result-{split}"
        if not protocol.exists():
            raise ValueError("缺少训练前冻结的评测协议；不能把训练后生成的协议当作独立留出评测。")
        artifacts.verify(protocol)
        if not (result / "manifest.json").exists():
            factory_evaluate(bundle, protocol, result, adapter=selected["adapter"], resume=result.exists())
        else:
            artifacts.verify(result)
        # Keep semantic scores outside the sealed Factory output.
        semantic_path = root / f"semantic-{split}"
        semantic_path.mkdir(exist_ok=True)
        if not (semantic_path / "responses.jsonl").exists():
            import shutil
            shutil.copyfile(result / "responses.jsonl", semantic_path / "responses.jsonl")
        outputs[split] = {"deterministic": artifacts.read_json(result / "scores.json"),
                          "semantic": judge(root, semantic_path, backend)}
    previous = None
    for old in registry.list():
        if old["id"] == root.name:
            continue
        candidate = registry.get(old["id"])
        path = registry.directory(old["id"])
        if not (path / "selected-model.json").exists() or "evaluate" not in candidate["results"]:
            continue
        model = json.loads((path / "selected-model.json").read_text())
        if (candidate["spec"]["character"] == spec.character and candidate["spec"]["world"] == spec.world
                and model["base"]["sha256"] == selected["base"]["sha256"]):
            previous = (path, model)
            break
    # Existing Isekaijoucho usage preference is a baseline, never an automatic promotion.
    if previous is None:
        from .contracts import project_root
        from lf_tools.paths import recorded_path
        from lf_tools.models import identify
        preset = json.loads((project_root() / "presets/isekaijoucho.json").read_text())
        state_file = project_root() / preset["existing_model_registry"]
        if spec.character in [preset["name"], *preset["aliases"]] and state_file.exists():
            historical = json.loads(state_file.read_text())
            base_path = recorded_path(project_root().parent / historical["base_model_path"])
            adapter_path = recorded_path(project_root().parent / historical["adapter_path"])
            if base_path.is_dir() and adapter_path.is_dir() and identify(base_path)["sha256"] == selected["base"]["sha256"]:
                previous = (Path(historical["release_id"]), {"adapter": str(adapter_path)})
    comparison = {"status": "no_compatible_previous_run", "independent_final_test": True}
    if previous:
        path, model = previous
        rerun = root / "previous-on-current-protocol"
        try:
            bundle.evaluation = Evaluation.model_validate(artifacts.read_json(root / "protocol-heldout/protocol.json")["evaluation"])
            if not (rerun / "manifest.json").exists():
                factory_evaluate(bundle, root / "protocol-heldout", rerun, adapter=model["adapter"], resume=rerun.exists(), regression=True)
            else:
                artifacts.verify(rerun)
            import shutil
            semantic_previous = root / "semantic-previous"
            semantic_previous.mkdir(exist_ok=True)
            shutil.copyfile(rerun / "responses.jsonl", semantic_previous / "responses.jsonl")
            old_semantic = judge(root, semantic_previous, backend)
            current_semantic = outputs["heldout"]["semantic"]
            if old_semantic["cases"] != current_semantic["cases"]:
                raise ValueError("历史对照的实际评测数量不一致")
            if not (root / "comparison").exists():
                compare(rerun, root / "result-heldout", root / "comparison")
            comparison = {"status": "same_protocol_rerun", "previous_run": path.name,
                "report": str(root / "comparison/comparison.json"), "independent_final_test": False,
                "semantic_pass_count_delta": {key: current_semantic["passed"][key] - old_semantic["passed"][key]
                    for key in current_semantic["passed"]},
                "previous_semantic": old_semantic,
                "label": "历史模型同题回归对照；不参与本轮选模"}
        except (ValueError, RuntimeError, OSError) as exc:
            comparison = {"status": "historical_only", "previous_run": path.name,
                          "reason": type(exc).__name__, "delta_computed": False}
    deterministic = outputs["heldout"]["deterministic"]
    semantic = outputs["heldout"]["semantic"]
    passed = (semantic["cases"] == spec.eval_cases_per_split
              and not any(deterministic[k] for k in ("empty", "truncated", "repeated"))
              and all(n == semantic["cases"] for n in semantic["passed"].values()))
    report = {"execution_completed": True, "quality_passed": passed, "user_accepted": False,
        "gate": "v1: all automatic dimensions pass, no empty/truncated/looping responses; not human likeness certification",
        "results": outputs, "comparison": comparison, "api_usage": backend.usage()}
    write_json(root / "evaluation-report.json", report)
    return report
