---
name: persona-evidence
description: 整理角色身份、剧情范围、说话人与可核对的原文跨度。用于收集资料、冻结来源和设计评测题。
---

# 资料与证据整理

区分角色本人台词、叙述与第三方评价。标记作品、已知时间范围、证据 ID、说话人和不确定性。缺少出处、互相冲突或超出知识边界的事实只能标为缺口。将搜索线索与可引用原文分开。

通过 `persona-loom workflow status RUN_ID` 读取当前阶段、确认指纹和文件清单。执行阶段使用 `persona-loom workflow resume RUN_ID`。用户确认后使用 `persona-loom workflow approve RUN_ID FINGERPRINT --advance`。脚本复用仓库的 persona_data 与 lf_tools，不修改已确认产物。

从仓库根目录运行 `.venv-app/bin/python scripts/skill_stage.py evidence RUN_ID`，读取此技能对应的产物路径、拒收原因和指纹。在任务已获准开始时传入 `--start`，启动同一后台阶段。
