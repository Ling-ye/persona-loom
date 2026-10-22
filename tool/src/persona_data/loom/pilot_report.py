"""Export compact diagnostic receipts and a human-readable result from actual runs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import file_hash, read_rows, write_json


def archive_receipts(delivery, artifacts, runs):
    delivery, artifacts = Path(delivery), Path(artifacts)
    output = delivery / "execution-receipts"
    if output.exists():
        return verify_bundle(output)
    index = []
    compact = {"manifest.json", "binding.json", "request.json", "status.json", "started.json", "source.json",
               "native-receipt.json", "training-result.json", "preflight-result.json", "environment.json",
               "reload-check.json", "trainer_state.json", "train.yaml", "labels.json", "label-audit.json",
               "audit.json", "scores.json", "responses.jsonl", "protocol.json", "posttrain-binding.json",
               "prepare.log", "preflight.log", "reload.log", "inference.log"}
    sources = [("artifacts/" + str(p.relative_to(artifacts)), p) for p in artifacts.rglob("*")
               if p.is_file() and (p.name in compact or p.parent.name == "checkpoint-checks")
               and "preflight-adapter" not in p.parts and "tokenized" not in p.parts]
    for run in runs:
        run = Path(run)
        verify_bundle(run)
        sources.extend(("runs/" + run.name + "/" + str(p.relative_to(run)), p) for p in run.rglob("*")
                       if p.is_file() and p.name in compact)
    progress = delivery / "progress.json"
    if progress.exists():
        for step in json.loads(progress.read_text()).get("steps", []):
            log = Path(step["log"])
            if log.is_file():
                sources.append(("controller-logs/" + log.name, log))
    with artifact_stage(output) as stage:
        for relative, source in sorted(sources):
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            index.append({"exported": relative, "source": str(source.resolve()), "sha256": file_hash(target)})
        write_json(stage / "sources.json", index)
        manifest = {"kind": "pilot_diagnostic_receipt_archive", "weights_included": False,
                    "files": {str(p.relative_to(stage)): file_hash(p) for p in stage.rglob("*") if p.is_file()}}
        write_json(stage / "manifest.json", manifest)
    return manifest


def write_summary(delivery, release):
    delivery, release = Path(delivery), Path(release)
    report = json.loads((delivery / "report.json").read_text())
    labels = json.loads((release / "factory-labels.json").read_text())
    logical = read_rows(release / "conversations.jsonl")
    selected = report["recommended_diagnostic_candidate"]
    replies = sum(len(r["supervised_assistant_indices"]) for r in logical)
    multi = sum(r["plan"]["turns"] > 1 for r in logical)
    lines = ["# R15 多轮 SFT 开发诊断结果", "",
        f"R15 已发布 {len(logical)} 段逻辑对话，训练 100、开发 20；其中 {multi} 段多轮，共 {replies} 个监督回复。",
        f"真实 Factory 编码最大 {max(r['tokens'] for r in labels['records'])} token，全部指定回复通过监督标签检查，无静默截断。", "",
        f"本轮推荐的诊断候选是 **{selected['version']}**。它依据开发集的错误、规则、重复和损失排序；人物感仍待人工查看。当前默认模型仍为 v9。", "",
        "| 模型 | 无据经历 / 记忆矛盾回合 | 规则与回应联合通过 | 重复回合率 | 开发损失 | 通用题正确数 |",
        "| --- | --- | --- | --- | --- | --- |"]
    for candidate in report["candidates"]:
        metrics = candidate["metrics"]
        loss = f"{candidate['validation_loss']:.4f}" if "validation_loss" in candidate else "—"
        correct = sum(v["passed"] for v in candidate["general_regression"]["details"])
        lines.append(f"| {candidate['version']} | {metrics['unsupported_experience_turns']} / {metrics['memory_conflict_turns']} "
            f"| {metrics['joint_rule_and_responsive_rate']:.1%} | {metrics['repetition_rate']:.1%} | {loss} | {correct}/12 |")
    full = report["selected_full_prompt_metrics"]
    lines += ["", f"推荐候选改用完整规则提示后的联合通过率为 {full['joint_rule_and_responsive_rate']:.1%}；"
        f"无据经历 {full['unsupported_experience_turns']} 回合、记忆矛盾 {full['memory_conflict_turns']} 回合。", "",
        "开发协议固定为 20 个试样开发情境、4 个各 12 轮的跨会话用例，以及独立统计的 12 个通用回归题。"
        "模型只承接自己的真实回复；原 200 个冻结情境没有被用于本轮评测。", "",
        "上述语义判断来自同源自动评委，尚未证明人物感评审可靠。同一情境的回合不是独立样本；"
        "12 个通用题也不足以证明正式能力保留门槛。无据经历表示本轮材料无法支持，不表示已证明该陈述为假。", "",
        "[查看 12 组匿名开场比较和 4 段实际多轮记录](human-review/review.html)。所有新人工标签保持未填写；理由可选。", "",
        "逐轮失败位于各 `scores/<模型>/failures.jsonl`；完整指标、四项目标分项和调用凭据位于同目录。"
        "`execution-receipts/` 保存编码、显存、优化器与重新加载回执及实际推理输出。模型权重保存在本地资产目录，"
        "`selected-chat.yaml` 指向推荐候选。", "",
        "此次交付是开发诊断候选，没有授予正式扩量、DPO、人物感验收或默认模型切换批准。", ""]
    (delivery / "README.md").write_text("\n".join(lines), encoding="utf-8")
