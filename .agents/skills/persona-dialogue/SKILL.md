---
name: persona-dialogue
description: 根据已冻结证据设定场景并生成多轮对话。用于试样、扩量和按来源导出训练集。
---

# 角色对话生成

只用当前分区的证据计划和生成场景。用户开场自然，学生仅看到真实 user/assistant 消息。根据说话人的原文学习表达，事实使用明确支持的证据。角色卡、审核说明与拟定的后续剧情只供教师使用。

通过 `persona-loom workflow status RUN_ID` 读取当前阶段、确认指纹和文件清单。执行阶段使用 `persona-loom workflow resume RUN_ID`。用户确认后使用 `persona-loom workflow approve RUN_ID FINGERPRINT --advance`。脚本复用仓库的 persona_data 与 lf_tools，不修改已确认产物。

从仓库根目录运行 `.venv-app/bin/python scripts/skill_stage.py dialogue RUN_ID`，读取此技能对应的产物路径、拒收原因和指纹。在任务已获准开始时传入 `--start`，启动同一后台阶段。
