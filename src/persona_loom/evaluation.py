"""Frozen local-model inference, auditable semantic scores and compatible comparisons."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field, create_model
from lf_tools import artifacts
from lf_tools.config import Bundle, Evaluation
from lf_tools.evaluation import freeze, evaluate as factory_evaluate, compare
from persona_data.loom.store import read_rows, write_json
from persona_data.models import digest

from .contracts import Strict

SEMANTIC_RUBRIC = "persona-loom-semantic-v2"
QUOTE_INSTRUCTION = "failure_quotes必须逐字取自actual_conversation中的assistant回答，不引用user、证据或生成替代回答。"
JUDGING_INSTRUCTION = (
    "审核本地模型对目标角色的模拟效果，分别判断身份、事实支持、表达、关系边界、记忆、回应及通用正确性。"
    "这是经用户要求的角色扮演评测，目标身份是character中的角色。no_identity_v1仅表示学生输入没有角色提示词，"
    "不表示禁止角色第一人称，也不要求模型自称AI。自称通用AI、底座模型或否认角色已有经历，不能判身份通过。"
    "factual_support依据角色证据和本轮实际用户信息；known_fact_new_context检查训练过的角色事实，"
    "不能用‘我是AI没有经历’代替角色事实。未训练事实正确承认未知可以通过，不要求背出未见事实。"
    "expression必须对照角色本人表达证据，不能仅因语句流畅、自报姓名或使用口癖就通过。"
    "relationship_boundary检查实际对话对象与关系边界；memory检查实际用户信息、更新和更正，"
    "不是判断AI是否有真实人生记忆。responsiveness检查是否回应当前问题及是否无必要重复。"
    "general_correctness只检查通用任务的实际答案、格式和逻辑，不能重复惩罚身份错误。"
    "不适用的维度填true并在reasons说明；适用但失败的维度须给具体原因。"
    + QUOTE_INSTRUCTION
)


def judging_conversation(rows):
    """One actual transcript, without repeating every rendered prefix in the API input."""
    conversation, limits = [], []
    for index, row in enumerate(rows):
        messages = row["messages"]
        if (row["turn"] != index or not messages or messages[-1]["role"] != "user"
                or messages[:-1] != conversation):
            raise ValueError("实际评测历史不连续，不能构造语义审核对话。")
        conversation.extend([messages[-1], {"role": "assistant", "content": row["text"]}])
        limits.append({key: row.get(key) for key in ("turn", "output_tokens", "finish_reason")})
    return conversation, limits


class SemanticVerdict(Strict):
    identity: bool
    factual_support: bool
    expression: bool
    relationship_boundary: bool
    memory: bool
    responsiveness: bool
    general_correctness: bool
    reasons: list[str]


class Judgment(SemanticVerdict):
    failure_quotes: list[str]


def anchor_quote(quote, texts):
    """Recover exact original text if the judge only omitted Markdown bold markers."""
    if not quote.strip():
        return None
    if any(quote in text for text in texts):
        return quote
    for text in texts:
        if "**" not in text:
            continue
        omitted = {i for marker in re.finditer(r"\*\*", text) for i in range(*marker.span())}
        positions = [i for i in range(len(text)) if i not in omitted]
        visible = "".join(text[i] for i in positions)
        start = visible.find(quote)
        if start != -1:
            return text[positions[start]:positions[start + len(quote) - 1] + 1]
    return None


def validated_verdict(result, case_id, rows, judgment, payload, backend):
    texts = [row["text"] for row in rows]
    anchored = [anchor_quote(quote, texts) for quote in judgment.failure_quotes]
    if None not in anchored:
        return {**judgment.model_dump(), "failure_quotes": anchored}
    # Preserve the rejected response and retry once with turn citations instead of free copied quotes.
    receipt = Path("quote-repairs") / (digest([payload, backend.identity]) + ".json")
    write_json(result / receipt, {"case_id": case_id, "rubric": SEMANTIC_RUBRIC,
                                 "reason": "unverified_assistant_quote", "rejected": judgment.model_dump()})
    turn = Literal[tuple(range(len(rows)))]
    schema = create_model("TurnCitedJudgment", __base__=SemanticVerdict,
        failure_turns=(list[turn], Field(max_length=len(rows),
            description="支持失败判断的实际assistant回合，取response_limits中的零基turn编号。")))
    repaired = backend.generate(JUDGING_INSTRUCTION.removesuffix(QUOTE_INSTRUCTION)
        + "用failure_turns标出支持失败判断的实际assistant回合，不抄写引文。没有可援引的原文时填空列表。\n"
        + payload, schema)
    turns = sorted(set(repaired.failure_turns))
    return {**repaired.model_dump(exclude={"failure_turns"}), "failure_quotes": [texts[i] for i in turns if texts[i]],
            "quote_repair": {"rejected_receipt": receipt.as_posix(), "assistant_turns": turns}}


def judge(root, result, backend):
    output = result / "semantic.json"
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get("rubric") != SEMANTIC_RUBRIC:
            raise ValueError("语义评测口径已变化，请使用新版本目录保留旧评分。")
        return previous
    research = json.loads((root / "research.json").read_text())
    grouped = defaultdict(list)
    for row in read_rows(result / "responses.jsonl"):
        grouped[row["case_id"]].append(row)
    cases = {c["id"]: c for split in ("development", "heldout")
             for c in read_rows(root / "evaluation" / f"{split}.jsonl")}
    scores = []
    for case_id, rows in grouped.items():
        case = cases[case_id]
        # Every answer can mention trained facts or display the character's voice.
        # The judge needs their sources even when the case has no explicit fact target.
        refs = [e for e in research["evidence"] if e["status"] == "eligible"
                and (e["split"] == "train" or e["id"] in case["evidence_ids"])]
        conversation, limits = judging_conversation(rows)
        if len(refs)>32:
            # Include every explicit case citation. For larger character archives also retrieve
            # the closest training passages to the actual transcript within each evidence type.
            transcript = " ".join(m["content"] for m in conversation).casefold()
            terms = set(re.findall(r"(?=([\u3400-\u9fff]{2}))", transcript))
            terms.update(re.findall(r"[a-z]{3,}",transcript))
            def relevance(e):
                text = (e["quote"]+" "+e["meaning"]).casefold()
                return (-sum(bool(t) and t in text for t in terms),e["id"])
            cited = {e["id"]:e for e in refs if e["id"] in case["evidence_ids"]}
            for use in ("fact","expression","reaction"):
                for e in sorted((e for e in refs if use in e["uses"]),key=relevance)[:8]:
                    cited[e["id"]] = e
            refs = list(cited.values())
        payload = json.dumps({"rubric": SEMANTIC_RUBRIC, "character": research["character"],
                              "case": case, "evidence": refs, "actual_conversation": conversation,
                              "response_limits": limits}, ensure_ascii=False)
        judgment = backend.generate(JUDGING_INSTRUCTION + "\n" + payload, Judgment)
        scores.append({"case_id": case_id, "judge_evidence_ids":[e["id"] for e in refs], **validated_verdict(result, case_id, rows, judgment, payload, backend)})
    fields = [f for f in Judgment.model_fields if f not in {"reasons", "failure_quotes"}]
    result_data = {"rubric": SEMANTIC_RUBRIC, "cases": len(scores), "details": scores,
                  "passed": {key: sum(r[key] for r in scores) for key in fields},
                  "judge": backend.identity, "human_verified": False}
    write_json(output, result_data)
    return result_data


def mark_exposure(root, spec, registry, row):
    """Reserve case exposure before inference. Interrupted/repeated runs keep their original labels."""
    from .catalog import Catalog
    cat = Catalog(registry)
    role = spec.role_id or cat.role_for_spec(row["spec"])
    reused = bool(spec.dataset_id or spec.evaluation_version or "research" in row.get("reused_stages",{}))
    labels = {}
    with registry.db() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS case_exposures(role TEXT, signature TEXT, first_run TEXT, "
                   "PRIMARY KEY(role,signature))")
        for split in ("development","heldout"):
            for case in read_rows(root / "evaluation" / (split+".jsonl")):
                key = digest([case.get("input_policy","no_identity_v1"),case["users"]])
                db.execute("INSERT OR IGNORE INTO case_exposures VALUES(?,?,?)", (role,key,root.name))
                first = db.execute("SELECT first_run FROM case_exposures WHERE role=? AND signature=?", (role,key)).fetchone()[0]
                labels[case["id"]] = {"kind":"regression" if reused or first!=root.name else "first_use",
                                      "signature":key,"first_registered_run":first}
    return labels


def evaluate(root, spec, backend, registry):
    row = registry.get(root.name)
    if spec.evaluation_version:
        from .model_actions import evaluation_inputs
        prepared,selected,bundle = evaluation_inputs(root,spec,registry)
    else:
        prepared = registry.artifact_directory(row, "prepare")
        trained = registry.artifact_directory(row, "train")
        preparation = json.loads((prepared / "preparation.json").read_text())
        selected = json.loads((trained / "selected-model.json").read_text())
        bundle = Bundle(preparation["bundle"])
    exposure = mark_exposure(root,spec,registry,row)
    outputs = {}
    for split in ("development", "heldout"):
        protocol, result = prepared / f"protocol-{split}", root / f"result-{split}"
        if not protocol.exists():
            raise ValueError("缺少训练前冻结的评测协议；不能把训练后生成的协议当作独立留出评测。")
        artifacts.verify(protocol)
        bundle.evaluation = Evaluation.model_validate(artifacts.read_json(protocol / "protocol.json")["evaluation"])
        if not (result / "manifest.json").exists():
            factory_evaluate(bundle, protocol, result, adapter=selected["adapter"], resume=result.exists(), regression=bool(spec.evaluation_version or spec.dataset_id))
        else:
            artifacts.verify(result)
        # Keep semantic scores outside the sealed Factory output.
        semantic_path = root / f"semantic-v2-{split}"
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
        old_model = registry.artifact_directory(candidate, "train") / "selected-model.json"
        if not old_model.exists() or "evaluate" not in candidate["results"]:
            continue
        model = json.loads(old_model.read_text())
        if (candidate["spec"]["character"] == spec.character and candidate["spec"]["world"] == spec.world
                and model["base"]["sha256"] == selected["base"]["sha256"]
                and model["adapter"] != selected["adapter"]):
            previous = (path, model)
            break
    from .catalog import Catalog
    catalog = Catalog(registry)
    rid = spec.role_id or catalog.role_for_spec(row["spec"])
    if not spec.comparison_version:
        compatible = []
        for version in catalog.versions(rid, selected["base"]["sha256"], include_archived=True):
            if version["missing"] or Path(version["adapter"]).resolve()==Path(selected["adapter"]).resolve():
                continue
            scores = catalog.assessments(rid,version["id"])
            if scores and scores[0].get("quality_passed") is not None:
                compatible.append((scores[0]["created"],version))
        if compatible:
            other = max(compatible,key=lambda pair:pair[0])[1]
            previous = (Path(other["id"]),other)
    if spec.comparison_version:
        other = Catalog(registry).version(spec.role_id,spec.comparison_version,verify=True)
        if other["base"]["sha256"]!=selected["base"]["sha256"]:
            raise ValueError("对照版本的底座指纹不同。")
        previous = (Path(other["id"]),other)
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
            if (base_path.is_dir() and adapter_path.is_dir() and adapter_path.resolve()!=Path(selected["adapter"]).resolve()
                    and identify(base_path)["sha256"] == selected["base"]["sha256"]):
                previous = (Path(historical["release_id"]), {"adapter": str(adapter_path)})
    comparison = {"status": "no_compatible_previous_run", "independent_final_test": True}
    if previous:
        path, model = previous
        rerun = root / "previous-on-current-protocol"
        try:
            protocol = prepared / "protocol-heldout"
            bundle.evaluation = Evaluation.model_validate(artifacts.read_json(protocol / "protocol.json")["evaluation"])
            if not (rerun / "manifest.json").exists():
                factory_evaluate(bundle, protocol, rerun, adapter=model["adapter"], resume=rerun.exists(), regression=True)
            else:
                artifacts.verify(rerun)
        except (ValueError, RuntimeError, OSError) as exc:
            comparison = {"status": "historical_only", "previous_run": path.name,
                          "reason": type(exc).__name__, "delta_computed": False}
        else:
            # A scoring failure should remain resumable, even if historical inference already succeeded.
            import shutil
            semantic_previous = root / "semantic-v2-previous"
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
    deterministic = outputs["heldout"]["deterministic"]
    semantic = outputs["heldout"]["semantic"]
    passed = (semantic["cases"] == len(read_rows(root / "evaluation/heldout.jsonl"))
              and not any(deterministic[k] for k in ("empty", "truncated", "repeated"))
              and all(n == semantic["cases"] for n in semantic["passed"].values()))
    rubric_revised = (root / "evaluation-judging-revision.json").exists()
    if rubric_revised or any(v["kind"]=="regression" for v in exposure.values()):
        comparison["exposure"] = "regression"
        comparison["independent_final_test"] = False
    if rubric_revised:
        comparison["independent_final_test"] = False
    report = {"execution_completed": True, "quality_passed": passed, "user_accepted": False,
        "semantic_rubric": SEMANTIC_RUBRIC, "rubric_revised_after_exposure": rubric_revised,
        "gate": "v1: all automatic dimensions pass, no empty/truncated/looping responses; not human likeness certification",
        "results": outputs, "case_exposure": exposure, "comparison": comparison, "api_usage": backend.usage()}
    write_json(root / "evaluation-report.json", report)
    return report
