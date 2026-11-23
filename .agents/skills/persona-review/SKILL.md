---
name: persona-review
description: 独立审核角色对话、来源分区和实际模型回答。用于审核试样、拒收记录和冻结题集语义评分。
---

# 独立质量审核

独立检查受监督回复的事实、说话人、关系和知识边界。引用可逐字核验的原话，说明失败发生在哪一轮。检查分区泄漏与隐藏提示。证据不足或协议不完整时记录失败，不能用生成器自评代替审核。

通过 `persona-loom workflow status RUN_ID` 读取当前阶段、确认指纹和文件清单。执行阶段使用 `persona-loom workflow resume RUN_ID`。用户确认后使用 `persona-loom workflow approve RUN_ID FINGERPRINT --advance`。脚本复用仓库的 persona_data 与 lf_tools，不修改已确认产物。

从仓库根目录运行 `.venv-app/bin/python scripts/skill_stage.py review RUN_ID`，读取此技能对应的产物路径、拒收原因和指纹。在任务已获准开始时传入 `--start`，启动同一后台阶段。
