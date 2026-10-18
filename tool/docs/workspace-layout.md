# 独立数据工程与训练工程

PersonaLoom 保持 `tool/`、`data/`、`benchmarks/`、`workspace/` 四部分。根目录 `.venv/` 只安装数据工具依赖。训练在并列的 `llama-factory/`，其 GPU、辅助工具和评测各有环境。

## 离线交付

```bash
.venv/bin/persona-data export-records \
  --records data/Isekaijoucho/datasets/v10-sft-dpo/sft-v1/records.jsonl \
  --output workspace/exports/my-sft
```

导出保留 records 原始字节、来源、审核、错误历史和逐样本监督模式，并生成文件哈希。封存 test 不生成训练输入。使用训练仓库的 `lf-tools data import` 和 `prepare` 读取快照；数据工具不直接启动训练。

偏好对仍由 `persona-data preferences build/validate/export` 生成和审核，共同上下文、chosen/rejected 与来源绑定沿用既有规则。快照成功导出不等于人物质量已验收。

`prepare-factory` 保留兼容命令，但只调用显式指定的训练 Python：

```bash
.venv/bin/persona-data prepare-factory \
  --records workspace/exports/my-sft/records.jsonl \
  --model ../../llm-training-assets/models/Qwen3.5-4B --output ../../llm-training-assets/artifacts/prepared/my-tokens \
  --factory-python ../llama-factory/.venv/bin/python
```

训练环境需安装 `llama-factory/project` 包；同一编码器校验 all/last assistant、错误历史屏蔽和无目标截断。可用 `PERSONA_FACTORY_PYTHON` 指定解释器。该步骤是可选的，普通导出无需安装 torch 或 Transformers。

## 路径与历史

旧 `persona-data/.venv` 已退出活跃入口。本机生成 CLI 在 `workspace/runtime/`；四份旧角色配置已调整相对路径。历史评分工具的 CLI 还可由 `PERSONA_CODEX_COMMAND` 显式配置。

共享模型、训练产物与历史归档现在位于源码工作区同级的 `llm-training-assets/`。源码工作区只保留两个 Git 仓库。

旧 `lab/` 位于 `llm-training-assets/archive/lab/`。历史 sources/manifest 原文不变，`workspace_paths.py` 将旧引用解析到归档位置；内容哈希不匹配仍会拒绝读取为有效冻结来源。

两个依赖真实 v8 材料的历史测试通过 `PERSONA_HISTORICAL_SCORING_ROOT` 显式启用；当前 v9 状态不能作为冻结 v8 夹具。普通测试和基于临时夹具的评分测试仍默认执行。

最终目录迁移记录在训练仓库的 `project/docs/external-assets-20261018.md`；首次整理记录仍在 `project/docs/migration-20261018.md`。本次未恢复 v10，也未将任何烟测结果作为正式模型发布。
