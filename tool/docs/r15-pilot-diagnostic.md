# R15 多轮 SFT 开发诊断

本轮先补齐同一 R15 指纹下的 120 段数据，再从干净 Qwen3.5-4B 训练两组小规模适配器。现有原文确认、40 组人工选择和 8 段抽查作为历史反馈保留；两条明确的审美理由通过行为档案绑定。新增 R15 数据和实际模型的人物感仍待训练结束后人工查看。

## 执行与恢复

在 PersonaLoom 仓库根目录、已安装的 WSL 虚拟环境中执行：

```bash
.venv/bin/python tool/scripts/complete_r15_pilot.py
.venv/bin/python tool/scripts/run_r15_diagnostic.py
```

不要同时启动同一控制器的第二个进程。第一个命令核对原有 12 段、生成指纹和教师配置，依次补齐 24、60、120 段，每个检查点重新运行逐轮、隔离和真实 Factory 标签审计，最后发布不可变数据。对话并发与教师请求上限均为 2。语义尝试用尽或技术故障无法恢复时停止并保存，不以重复样本补数。

第二个命令只有在完整发布通过验证后才继续。可以使用 `--phase prepare`、`--phase train` 或 `--phase evaluate` 分阶段执行；默认 `all` 按顺序执行。完成的目录先验证哈希再复用，不覆盖历史。训练前冻结开发协议，GPU 阶段共用资产目录中的 `gpu.lock`。

控制器为子进程显式设置本仓库和 Factory 的 `PYTHONPATH`，让训练辅助环境、推理 worker 共用同一 agent 渲染器；模型使用本地路径并启用离线模式，无需把 PersonaLoom 重复安装进两个 Factory 虚拟环境。

状态、日志和资产分别保存在：

- `data/Isekaijoucho/pilot-v2/r15-completion-v1/`：原有 12 段哈希、24/60/120 检查点及发布进度。
- `data/Isekaijoucho/pilot-v2/r15-sft-diagnostic-v1/`：开发协议、训练配置、准入、评分、报告和人工抽查包。
- `workspace/loom-pilot-v2-r15/logs/`：每次控制器子命令的独立日志。
- 相邻 `llm-training-assets/artifacts/pilot-r15-diagnostic-v1/`：真实编码、显存预检、推理与检查点验证。
- 相邻 `llm-training-assets/artifacts/runs/custom-strict-v1-pilot-v2-r15-diagnostic-lr*/`：实际训练回执和本地权重。

显存或数值预检失败后保留诊断并停止 GPU 阶段。中断训练只能从本实验目录内、通过原生回执和 CPU 参数检查的完整检查点恢复；没有合格检查点时先诊断，不重写原运行。

## 新增 CLI

旧校准和实验导出接口继续可用。诊断入口单独管理准入，不能授予正式扩量批准。

```text
persona-loom pilot-development WORKSPACE RELEASE OUTPUT REGRESSION TEACHER_CONFIG
persona-loom pilot-experiments WORKSPACE RELEASE FACTORY_ROOT MODEL SUITE OUTPUT --feedback FEEDBACK
persona-loom score-pilot WORKSPACE RELEASE SUITE ACTUAL_RUN OUTPUT VERSION TEACHER_CONFIG
persona-loom pilot-model-review SUITE SELECTED_RUN V9_RUN OUTPUT
persona-loom import-pilot-model-review BUNDLE DRAFT OUTPUT
```

准入要求完整的 100/20 数量、类别和长度配额、来源隔离、逐轮审核及真实监督标签。数据、行为规则、已保存的人工反馈和开发协议均绑定哈希，明确记录人工选择已完成、自动人物感评委未可靠、新版人工评价待完成和允许诊断训练。

## 训练与评测边界

两组训练分别使用学习率 `5e-5` 和 `1e-4`，均为 4-bit QLoRA、BF16、rank 16、alpha 32、dropout 0.05、4096 token、batch 1、梯度累积 16、2 epoch、seed 42。关闭思考和 packing，普通样本监督所有合格 assistant 回复。先检查最长样本，再通过原生 `llamafactory-cli train` 训练。预检权重不作为训练起点。

完成回执之外，还核验每个检查点的有限张量、实际 LoRA B 更新、优化器步数、调度器和配置绑定，并重新加载最终适配器。保留每个 epoch 的检查点，不修改当前 v9 模型指针。

开发协议包含 20 个原开发情境的独立用户脚本和 4 个跨会话用例，每个跨会话用例 12 轮、三个会话。脚本生成不接收该情境的教师参考回复，闭卷事实题只基于训练目标实际使用的公开陈述；其余知识题覆盖给定资料和未知信息。既有 12 个通用回归题单独报告。原 200 个冻结情境不进入本轮评测。

基座、v9 和四个 SFT 检查点使用相同短身份提示、agent 上下文和确定性解码，最多输出 512 token。每个模型只承接自己的实际历史，跨会话记忆只引用当时可获得的信息。推荐顺序为：无据经历与记忆矛盾较少、规则与回应联合通过率较高、重复较少、开发损失较低；并列时选择较低学习率和较早检查点。推荐候选另测完整规则提示。语义评分来自同源自动评委，不代表正式人物感验收。

## 训练后的集中查看

人工包包含 12 组相同输入的匿名开场比较，四个目标各三组，对照推荐候选和 v9；另有两段长对话和两段跨会话对话。所有选择初始为空，模型来源和自动判定不显示在页面中，映射另存。判断必填，理由可选；没有理由时保留缺失，不自动补写。

本地页面可保存草稿、恢复和导出。将导出的 `review-draft.json` 交给 `import-pilot-model-review`，结果保存在新的独立目录。缺失、重复、错误类型、错误绑定或被修改的候选会被拒绝，原始人工包保持不可变。

完成训练、评分或人工选择都不自动授予正式扩量、DPO 或默认模型切换批准。具体完成状态以真实进度与回执为准。
