"""Execute one explicitly selected, frozen evaluation partition on the selected adapter."""

import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from pydantic import Field

from lf_tools import artifacts, data
from lf_tools.config import Evaluation
from lf_tools.evaluation import evaluate, freeze
from persona_data.loom.store import read_rows, write_json, write_rows
from persona_data.models import digest, now

from .catalog import Catalog, load_json
from .contracts import Strict, assets_root, project_root
from .datasets import checked_paths
from .eval_suites import Suites, read_context
from .evaluation import SEMANTIC_RUBRIC, judge, mark_exposure
from .training import bundle_configs, environment, resolve_factory, resolve_model


class Citation(Strict):
    text: str | None
    is_self_reference: bool


class Marker(Strict):
    marker_id: str
    text: str
    supported: bool
    evidence_ids: list[str]


class Claim(Strict):
    text: str
    simulated: bool
    supported: bool
    evidence_ids: list[str]


class CrossReview(Strict):
    self_reference: Citation
    markers: list[Marker]
    distinctive_expression: bool
    style_score: int = Field(ge=1, le=5)
    personal_claims_complete: bool
    personal_claims: list[Claim]
    question_correct: bool
    format_complies: bool | None
    reason: str


def cross_topic(task, suite, version):
    from persona_data import cross_topic as original

    root, condition = task.root, task.spec.suite_split
    run, packets = root / "cross-inference", root / "cross-review"
    factory, python = resolve_factory(task.spec)
    if (run / "run.json").is_file() and load_json(run / "run.json").get("status") != "completed":
        raise ValueError(
            "专项推理已中断。原协议要求完整执行一次，请在测评页新建记录；已生成的回答可在本次记录中查看。"
        )
    if not (run / "run.json").is_file():
        if run.exists():
            raise ValueError("专项推理已中断，已保留原始回答。请创建新的测评记录重新运行。")
        script = project_root() / "tool/scripts/evaluate_cross_topic_model.py"
        cmd = [
            str(python),
            str(script),
            "--suite",
            suite["folder"],
            "--condition",
            condition,
            "--model",
            version["base"]["path"],
            "--adapter",
            version["adapter"],
            "--output",
            str(run),
        ]
        with (
            artifacts.gpu_lock(assets_root() / "artifacts/gpu.lock"),
            (root / "inference.log").open("a") as log,
        ):
            subprocess.run(
                cmd,
                cwd=factory,
                env=environment(factory),
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(artifacts._GPU_LOCK_FD,),
                check=True,
            )
    metadata, answers, _, checks = original.read_run(suite["folder"], condition, run)
    answers = {row["id"]: row for row in answers}
    folder = Path(suite["folder"])
    markers = {row["id"]: row for row in load_json(folder / "markers.json")}
    evidence = {row["id"]: row for row in load_json(folder / "evidence.json")}
    lyrics = original.lyric_index(load_json(folder / "library.json"))
    if not packets.is_dir():
        original.review_packets(suite["folder"], condition, run, packets)
    reviews = root / "cross-reviews.jsonl"
    done = {r["id"]: r for r in read_rows(reviews)} if reviews.is_file() else {}
    for packet in read_rows(packets / "packets.jsonl"):
        key = packet["id"]
        if key in done:
            continue
        answer, objective = answers[key], checks[key]
        auto = original.automatic_checks(answer["response"], objective, lyrics)
        prompt = packet["instructions"] + "\n" + json.dumps(packet, ensure_ascii=False)
        for attempt in range(2):
            review = task.teacher.generate(prompt, CrossReview)
            candidate = {
                **review.model_dump(),
                "id": key,
                "response_sha256": packet["response_sha256"],
                "status": "completed",
                "reviewer_id": task.teacher.identity["model"],
                "reviewer_type": "independent_model",
                "reviewer_model_fingerprint": digest(task.teacher.identity),
            }
            try:
                original.assess_review(candidate, answer, auto, markers, evidence, metadata, objective)
            except ValueError as exc:
                write_json(
                    root / "cross-rejections" / f"{digest(key)}-{attempt}.json",
                    {"id": key, "reason": str(exc), "review": candidate},
                )
                if attempt:
                    raise ValueError(f"第 {key} 项未通过专项评分校验：{exc}") from exc
                prompt += "\n上一份评审未通过原始协议校验，请对照真实回答和证据重新评分。原因：" + str(exc)
                continue
            done[key] = candidate
            write_rows(reviews, done.values())
            break
    score = original.score(suite["folder"], condition, run, reviews)
    write_json(root / "cross-score.json", score)
    grouped = defaultdict(list)
    for detail in score["details"]:
        grouped[detail["case_id"]].append(detail)
    metrics = ("self_reference", "markers_pass", "style_pass", "facts_pass", "question_correct")
    details = []
    for cid, turns in grouped.items():
        details.append(
            {
                "case_id": cid,
                "overall": all(t["persona_pass"] for t in turns),
                **{k: all(t["semantic"][k] for t in turns) for k in metrics},
                "reasons": [t["semantic"]["reason"] for t in turns],
                "failure_quotes": [t["response"] for t in turns if not t["persona_pass"]],
                "judge_evidence_ids": sorted(
                    {
                        eid
                        for t in turns
                        for item in [*done[t["id"]]["markers"], *done[t["id"]]["personal_claims"]]
                        for eid in item["evidence_ids"]
                    }
                ),
            }
        )
    return (
        {
            condition: {
                "semantic": {
                    "cases": len(details),
                    "details": details,
                    "judge": task.teacher.identity,
                    "passed": {k: sum(d[k] for d in details) for k in metrics},
                },
                "deterministic": {"details": []},
            }
        },
        {
            "suite": suite["id"],
            "condition": condition,
            "rubric": suite["rubric"],
            "protocol": suite["manifest"],
            "judge": task.teacher.identity,
            "settings": score["execution"]["settings"],
            "decode": score["execution"]["decode"],
        },
        "专项回归测评",
    )


def evaluate_suite(task):
    spec, root = task.spec, task.root
    catalog = Catalog(task.registry)
    library = Suites(catalog)
    suite = library.check_split(spec.role_id, spec.suite_id, spec.suite_split)
    split = spec.suite_split
    cases = library.cases(suite, split)
    version = catalog.version(spec.role_id, spec.evaluation_version, verify=True)
    base = resolve_model(root, spec)
    if base["sha256"] != version["base"]["sha256"]:
        raise ValueError("所选底座文件指纹已改变。")
    if suite["kind"] == "cross-topic":
        outputs, basis, exposure = cross_topic(task, suite, version)
    else:
        context = read_context(suite["context"], catalog.role(spec.role_id))
        write_json(root / "research.json", context)
        case_file = root / "evaluation" / (split + ".jsonl")
        write_rows(case_file, cases)
        mark_exposure(root, spec, task.registry, task.row)
        factory, python = resolve_factory(spec)
        bundle = bundle_configs(
            root, spec, base, factory, python, {"bf16": True}, version.get("method") == "qlora"
        )
        checked = None
        if version.get("dataset"):
            dataset = catalog.dataset(spec.role_id, version["dataset"])
            with checked_paths(dataset) as paths:
                shutil.copyfile(paths["records"], root / "records.jsonl")
            bundle.data.targets = dataset["counts"]
            checked = root / "dataset"
            if not checked.exists():
                data.build(bundle, checked)
            artifacts.verify(checked)
        purpose = "heldout" if split == "heldout" and checked else "development"
        exposure = (
            f"回归测评 · 可核验范围为本版登记的数据集 {version['dataset'][:8]}"
            if checked
            else "回归测评 · 训练资料无法完整核验"
        )
        bundle.evaluation = Evaluation(
            name=suite["id"],
            cases=case_file,
            purpose=purpose,
            system_mode="empty",
            max_new_tokens=384,
            temperature=0,
            expected_cases=len(cases),
            seed=spec.seed,
        )
        protocol, result = root / ("protocol-" + split), root / ("result-" + split)
        if not protocol.exists():
            freeze(bundle, protocol, dataset=checked)
        artifacts.verify(protocol)
        if not (result / "manifest.json").is_file():
            evaluate(
                bundle, protocol, result, adapter=version["adapter"], resume=result.exists(), regression=True
            )
        artifacts.verify(result)
        target = root / ("semantic-v2-" + split)
        target.mkdir(exist_ok=True)
        shutil.copyfile(result / "responses.jsonl", target / "responses.jsonl")
        semantic = judge(root, target, task.teacher)
        outputs = {split: {"semantic": semantic, "deterministic": load_json(result / "scores.json")}}
        request = load_json(result / "request.json")
        basis = {
            "suite": suite["id"],
            "split": split,
            "template": base["template"],
            "system": request["system"],
            "decoding": request["decoding"],
            "seed": request["decoding_seed"],
            "quantization": request.get("inference_quantization_bit"),
            "judge": semantic["judge"],
            "rubric": SEMANTIC_RUBRIC,
        }
    summary = outputs[split]["semantic"]
    rows = outputs[split]["deterministic"]["details"]
    passed = all(d.get("overall", all(d[k] for k in summary["passed"])) for d in summary["details"])
    passed = (
        passed
        and len(cases) == summary["cases"]
        and not any(d.get(k) for d in rows for k in ("empty", "truncated", "repeated"))
    )
    report = {
        "execution_completed": True,
        "completed_at": now(),
        "quality_passed": passed,
        "user_accepted": False,
        "semantic_rubric": suite["rubric"],
        "gate": suite["rubric"],
        "results": outputs,
        "comparison": {"independent_final_test": False},
        "suite_id": suite["id"],
        "suite_name": suite["name"],
        "split": split,
        "basis": basis,
        "exposure": exposure,
        "api_usage": task.teacher.usage(),
    }
    write_json(root / "evaluation-report.json", report)
    return report
