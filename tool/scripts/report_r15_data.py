"""Verify the published repair lineage and summarize the completed data delivery."""
import json
from collections import Counter

from complete_r15_repair import DATA, OUTPUT, RECIPE, RELEASE, ROOT, SOURCE, SOURCE_RECIPE, WORKSPACE

from persona_data.loom.cli import recipe_at
from persona_data.loom.performance import report as performance_report
from persona_data.loom.release import verify_release
from persona_data.loom.store import Store, file_hash, read_rows, write_json
from persona_data.models import digest, now


def main():
    manifest = verify_release(RELEASE)
    if not manifest.complete or manifest.counts != {"train": 100, "validation": 20}:
        raise ValueError("A complete 100/20 release is required")
    logical = read_rows(RELEASE / "conversations.jsonl")
    reused = read_rows(RELEASE / "dialogue-reuse.jsonl")
    source_recipe, recipe = recipe_at(SOURCE_RECIPE), recipe_at(RECIPE)
    with Store(SOURCE, read_only=True) as source, Store(WORKSPACE, read_only=True) as store:
        old = {r["id"]: r for r in source.objects("accepted") if r["plan"]["id"].startswith(source_recipe.id + ":")}
        new = {r["id"]: r for r in logical}
        if len(old) != 119 or len(reused) != 119 or len(logical) != 120:
            raise ValueError("Expected 119 unchanged dialogues plus one repaired dialogue")
        for receipt in reused:
            parent, child = old[receipt["source_record_id"]], new[receipt["target_record_id"]]
            if (receipt["source_record_sha256"] != digest(parent)
                    or receipt["target_record_sha256"] != digest(child)
                    or any(parent[k] != child[k] for k in ("messages", "annotations", "supervised_assistant_indices",
                                                          "generation_call_ids"))
                    or receipt["source_review_call_id"] != store.get("turn_review", child["id"])["call_id"]
                    or receipt["new_teacher_judgement"]):
                raise ValueError("An unchanged conversation or its cached review changed")
        scope = json.loads((DATA / "r15-completion-v1/execution-scope.json").read_text())
        by_plan = {r["plan"]["id"]: r for r in old.values()}
        if any(digest(by_plan[key]) != value for key, value in scope["preserved_first_12"].items()):
            raise ValueError("The first 12 accepted records changed")
        source_perf, repair_perf = performance_report(source, source_recipe), performance_report(store, recipe)
        retired = sorted(store.used_evaluations())
    if retired:
        raise ValueError("This data-only delivery must not consume evaluation cases")
    labels = json.loads((RELEASE / "factory-labels.json").read_text())
    lengths = [r["tokens"] for r in labels["records"]]
    if not labels["labels_verified"] or not labels["no_truncation"] or max(lengths) > 4096:
        raise ValueError("Factory labels or actual lengths failed")
    stats = manifest.statistics
    supervision = stats["multi_turn_supervision"]
    failures = sum(x["semantic_rejections"] for x in (source_perf, repair_perf))
    technical = sum(x["technical_failures"] for x in (source_perf, repair_perf))
    categories = {split: dict(Counter(r["plan"]["category"] for r in logical if r["plan"]["split"] == split))
                  for split in ("train", "validation")}
    summary = {
        "recorded_at": now(), "release": str(RELEASE.relative_to(ROOT)),
        "release_manifest_sha256": file_hash(RELEASE / "manifest.json"),
        "recipe_id": recipe.id, "counts": manifest.counts, "categories_by_split": categories,
        "logical_dialogues": len(logical), "multi_turn_supervision": supervision,
        "unchanged_dialogues": 119, "newly_repaired_dialogues": 1, "original_first_12_unchanged": True,
        "factory_labels_verified": True, "no_silent_truncation": True,
        "actual_tokens": {"minimum": min(lengths), "maximum": max(lengths),
                          "total_encoded": sum(lengths),
                          "supervised": sum(r["supervised_tokens"] for r in labels["records"])},
        "body_token_distribution": stats["body_distribution"], "body_token_deviation": stats["token_deviation"],
        "lyric_tokens": stats["lyrics"], "semantic_rejections_across_versions": failures,
        "technical_failures_across_versions": technical, "isolation": stats["isolation"],
        "natural_sources": stats["pilot"]["source_prerequisites"],
        "judge_scope": "same-source automatic review; cached judgements explicitly reused for 119 unchanged dialogues",
        "human_calibrated": False, "sft_started": False, "frozen_evaluations_consumed": 0,
        "next_action": "User decides when to start small-scale multi-turn SFT after reviewing the saved data",
        "upload_status": "pending_git_push"}
    for name, value in (("source-throughput.json", source_perf), ("repair-throughput.json", repair_perf),
                        ("delivery-summary.json", summary)):
        write_json(OUTPUT / name, value)
    rows = []
    names = {"alignment": "原始互动对齐", "knowledge": "事实与经历", "reaction": "情境反应",
             "memory": "记忆与关系", "general": "通用任务"}
    for category, name in names.items():
        rows.append(f"| {name} | {categories['train'][category]} | {categories['validation'][category]} |")
    split_profile = supervision["by_split"]
    body = "\n".join(f"- {names[k]}：{v:.2%}（目标 {recipe.token_mixture[k]:.0%}）"
                     for k, v in stats["body_distribution"].items())
    text = f"""# R15 修复版数据交付

已发布 120 段不同情境，训练 100 段、开发 20 段。SFT 暂缓，当前默认模型仍为 v9。

发布：`{RELEASE.name}`。状态：`{manifest.audit_status}`。完整清单及哈希见 [manifest.json](../../datasets/{RELEASE.name}/manifest.json)，详细统计见 [delivery-summary.json](delivery-summary.json)。

| 类别 | 训练 | 开发 |
| --- | ---: | ---: |
{chr(10).join(rows)}

训练长度配额：{split_profile['train']['turn_buckets']}；开发长度配额：{split_profile['validation']['turn_buckets']}。共 {supervision['multi_turn_records']} 段多轮对话、{supervision['supervised_assistant_turns']} 个监督回复，其中 {supervision['supervised_continuations']} 个为承接历史的后续回复。全部普通样本监督所有 assistant 回合，system/user 被屏蔽。实际 Factory 编码为 {min(lengths)}–{max(lengths)} token，上限 4096，无静默截断；两侧均保留 7–12 轮序列。

119 段原 R15 合格对话的正文、标注、监督回合和生成调用编号完全保留，包括最初 12 段。迁移产生新记录 ID，并保留转换链；原审核请求完全一致时才复用缓存判断，不记为新评审。唯一新生成情境将“60 字”限定于日记正文，另允许简短交流。用户批准、原开场及三次失败、修复开场和新的情境审核均在发布中保存。

原版及修复版合计 {failures} 次语义拒收、{technical} 次技术失败。所有最终目标通过逐轮自动审核；来源、事件、情境及衍生关系跨划分冲突为零。失败和局部重做记录完整保留，重试不增加逻辑对话数。吞吐分别记录在 [原版](source-throughput.json) 与 [修复版](repair-throughput.json)；缓存复用未算作新生成，也不据服务延迟宣称固定加速倍数。

正文 token 实际比例：

{body}

歌词单独计数；没有为补足 token 比例重复改写。24 段原始自然互动的人工确认继续有效；R14 的 40 组选项、8 段抽查及两条审美理由保留。新版人物感仍属于同源自动评审，未声称完成新版人工校准或模型验收。

本轮仅保存和上传数据。没有启动显存训练预检、SFT、模型推理或 DPO，200 个冻结情境未被消费。后续由用户决定何时启动小规模多轮 SFT。
"""
    (OUTPUT / "quality-report.md").write_text(text, encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("logical_dialogues", "counts", "actual_tokens", "sft_started")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
