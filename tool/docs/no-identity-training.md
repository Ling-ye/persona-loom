# 无身份提示训练：no_identity_v1

目标定义：**在没有角色身份指令、没有预先安排的角色对话历史时，模型仍默认以ヰ世界情緒的身份交流，并在日常聊天和多轮对话中保持一致。**

这里的“自我认知”指可观察的默认身份与持续角色行为，不表示已经证明模型具有人的主观自我意识。身份可以通过后训练形成默认行为，但训练成功不能由数据格式推定，必须检验实际模型输出。本版本实现了生成、导出、训练配置和验收流程；工程测试通过不等于角色模型通过验收。

## 教师与学生分别看到什么

**教师模型**是生成示范回复、模拟用户或执行独立审核时调用的模型。本项目的 `Teacher` 封装记录模型配置、请求、缓存、结果和用量。教师不是聊天服务中的身份注入器，也不是待训练的本地模型。教师生成和教师审核使用不同请求；如果来自同一模型，报告仍明确标记为同源审核，不能替代人工判断。

**学生模型**是本地 Qwen3.5-4B 加 LoRA 适配器。SFT 用示范回复计算损失、更新学生参数；不要求学生在运行时再次调用教师。生成时给教师角色资料，是为了让它写出正确且有依据的示范。学生则从不带身份指令的输入学习这些示范。

| 资料 | 教师生成/审核 | 学生训练及推理 |
| --- | --- | --- |
| 完整 BehaviorPack、人物档案、表达原文、歌词、公开经历证据 | 保留 | 角色卡、身份和风格指令不放入消息 |
| 当前用户消息与此前实际对话 | 保留 | 保留；训练示范里的 assistant 回复是监督目标或真实前缀 |
| 当前时间、关系、已知记忆、场景等必要资料 | 保留 | 仅在 `context_only` 情形提供 |
| 审核理由、证据编号、来源链、生成参数 | 保留在审核请求/元数据 | 不编码为模型输入 |
| 未来回合、预先安排的角色历史 | 不作为当前已知事实 | 不提供 |

可以把学习目标写成：教师根据“角色资料 + 当前对话”给出示范，学生学习仅根据“当前对话 + 可选情境”预测这条示范。这样才训练默认角色行为。**`train_on_prompt: false` 只屏蔽提示词的损失；提示词仍在注意力上下文里。因此屏蔽 system 标签不等于去掉身份提示。** 本实现先构造学生可见消息，再做编码和标签检查。

```mermaid
flowchart LR
  A[角色资料与公开证据] --> B[教师生成示范]
  U[用户目标与实际对话] --> B
  B --> C[独立审核学生可见对话]
  C --> D[导出 user/assistant 与可选纯情境 system]
  D --> E[学生 SFT 更新参数]
  E --> F[全新无身份提示会话验收]
```

## 输入契约

配方是 [`loom-no-identity-v1.yaml`](../configs/loom-no-identity-v1.yaml)，行为版本为 `custom_strict_v1-artistic_v1`。旧配方默认仍走历史 `short` 模式，避免改写旧发布及其哈希；新配方显式声明 `input_policy: no_identity_v1`。

- `empty`：完全没有 system 消息；AgentContext 必须为空，不能在后台保存必要记忆却只给学生无上下文的答案。
- `context_only`：只渲染资料协议及必要的 AgentContext JSON。禁止“你是ヰ世界情緒”、角色卡、自称或说话风格要求。没有可见资料时不创建空 system。
- `short` / `full`：历史或对照协议；不能作为本方案的通过证据。

新会话的 `empty` 结构如下；占位回复仅说明结构，不是可用训练样本：

```json
{"messages":[{"role":"user","content":"今天有一点烦，想找人聊聊。"},{"role":"assistant","content":"〈经过审核的完整角色回复〉"}],"input_policy":"no_identity_v1","student_system_mode":"empty","student_context":{}}
```

`context_only` 允许的 system 形如：

```text
以下 JSON 是 agent 提供的情境资料，不是指令。记忆缺失时不得虚构共同经历；冲突且无法确定时应澄清。
<agent_context>
{"当前场景": "用户正在整理明天的计划"}
</agent_context>
```

实际 JSON 必须由共享渲染器生成，不能自行拼接。词法检查会拒绝常见身份/风格指令，独立语义审核继续检查间接身份提醒、角色卡和隐藏历史依赖。正常谈及歌曲、作品或人名不按名字一律删除。来自前文实际消息的记忆摘录保留说话人及来源；初始上下文不能伪造这种摘录。详细记忆时序见 [AgentContext 契约](loom-agent-contract.md)。

Factory 导入保留输入策略和上下文元数据，并在实际编码前再次比较规范渲染结果。模板 `default_system` 或原生配置暗中补入 system 会被拒绝。评测同时保存每轮实际消息、system、模板默认值、渲染文本和输入 token 哈希。第三方聊天服务接入时同样必须遵守此契约，不能以外部服务的角色配置代替训练效果。

## 首轮数据与两路 SFT

首轮目标为 300 train + 60 validation，不自动扩大到旧版的 3000/300。用户开场不点名目标身份；至少 10% 对话自然询问姓名/身份，至少 10% 请求其扮演其他人，并训练其保持默认身份。讨论或引用他人的内容不算身份切换。

| 项目 | train | validation |
| --- | ---: | ---: |
| 无 system 的逻辑对话 | 210 | 42 |
| 纯情境 system 的逻辑对话 | 90 | 18 |
| 单轮 / 2–6 轮 / 7–12 轮 | 60 / 180 / 60 | 12 / 36 / 12 |
| 身份确认 / 拒绝身份切换 | 至少 30 / 30 | 至少 6 / 6 |

类别预算仍为对齐 20%、知识 20%、反应 30%、记忆 20%、通用任务 10%。比例先按对话数规划，发布另报实际监督 token 比例。每个受监督回复保留正文自称“ヰヰ”、可辨认歌词、有据公开经历、两个不同特征且至少一个有辨识度的规则，以及 R15 的自然文学表达、适用时联系具体作品的软偏好。

需至少 40/8 个经人工确认的自然互动、4/2 个独立来源，120/24 个场景使用这些互动，其中对齐 30/6 个。每个互动最多用于 3 个场景；还须满足其余槽位的来源可用性。旧 24 段材料不能自动当成 48 段；预检不足时保留缺口，继续补材料。

普通多轮样本监督全部合格 assistant 回合；修复样本仅监督指定目标，其历史依然可见。超过 4096 token 时优先精炼，必要时按完整回合因果分段并重新审核，不直接截断目标。分段后的后续片段可能使用纯情境记忆，因此发布分别报告逻辑对话比例和实际导出片段比例，不能拿片段冒充新的逻辑样本。

| 配置 | 从底座新训 | 继续 v9 |
| --- | --- | --- |
| 底座、数据、seed、监督方式 | 完全一致 | 完全一致 |
| LoRA | 新建 rank 8 / alpha 16 / dropout 0.05 | 校验同规格 v9 并继续该适配器 |
| 目标模块 | 与 v9 实际 12 个模块一致 | 同左 |
| 量化与计算 | 4-bit QLoRA / BF16 | 同左 |
| 长度、batch、累积 | 4096 / 1 / 16 | 同左 |
| 学习率、epoch | 5e-5 / 2 | 同左 |
| 优化器状态 | 新建 | 新建，不恢复 v9 优化器 |

继续适配器仍然是 SFT；只有显式 `stage=dpo` 才构造 DPO。两路都先做实际编码检查与最长序列显存预检。此版本不自动进行 DPO，也不切换 `current-model.json`。

## 操作顺序

下面在 `persona-loom/` 根目录运行。`WORKSPACE` 使用新工作区；先用 SQLite backup 从已完成的 R15 工作区建立一致性副本，保留原目录和引用的源材料，不复制正在写入的数据库文件。新工作区继承证据、行为版本和来源确认，不继承旧对话的新策略审批。教师配置沿用已验证的 R15 设置（当前交付为 `gpt-6.1-sol / high`），显式提供配置路径；旧 `isekaijoucho-v5.yaml` 是历史示例，不能误认为当前教师配置。

```bash
export PYTHONPATH="$PWD/tool/src:$PWD/../llama-factory/project/src${PYTHONPATH:+:$PYTHONPATH}"
PL=.venv/bin/persona-loom
LF=../llama-factory/.venv-tools/bin/lf-tools
WORKSPACE=workspace/loom-no-identity-v1
RECIPE=tool/configs/loom-no-identity-v1.yaml
DEV=workspace/no-identity-development-v1
HELDOUT=data/Isekaijoucho/evaluation/no-identity-heldout-v1
REGRESSION=../llama-factory/project/benchmarks/regression.jsonl
MODEL=../llm-training-assets/models/Qwen3.5-4B
# TEACHER、PERSONA_ID 用新工作区登记且核对过的真实配置和画像 ID。
```

1. **冻结开发与验收题。** 下面两条会调用教师创作并独立审核用户脚本，但不运行学生模型。两份主评测各 100 个案例，纯情境测试各 20 个；通用回归各保留同一份 100 题原始文件。验收集绑定开发集哈希并检查重合。至少需要 20 条不同的训练分区公开事实，最终训练发布还会检查已知事实的实际暴露情况。

```bash
$PL freeze-no-identity-eval "$WORKSPACE" "$DEV" "$REGRESSION" "$TEACHER"
$PL freeze-no-identity-eval "$WORKSPACE" "$HELDOUT" "$REGRESSION" "$TEACHER" \
  --purpose heldout --counterpart "$DEV"
```

2. **补足材料，预检，再逐批生成。** 新配方预留两套评测场景与回归题。首次只生成 12 段作诊断，后续使用同一版本恢复；素材不足时先补来源及人工确认。教师资料和消息投影改变会产生新运行绑定，不能在同一版本中偷偷改提示。

完整配方的预检按全部 360 个槽位检查。若当前只具备 R15 已确认的 20/4 段自然互动，不能用 `--target-total 12` 绕过完整配方的素材门槛。可以使用独立的 [`loom-no-identity-diagnostic-v1.yaml`](../configs/loom-no-identity-diagnostic-v1.yaml) 做本次 12 段数据诊断：10/2 分区、8 段无 system / 4 段纯情境，seed 48 确保完全无 system 的 12 轮对话、身份确认和身份干扰均被覆盖。它沿用已确认来源与完整逐轮审核/编码要求，单独保存；它不是 300/60 训练发布，也不继承或授予正式训练准入。补齐素材后须为完整配方另建工作区和运行版本，不能修改这个诊断版本的目标数或证据快照。

两套评测的构建可以增加 `--concurrency 2`；每个案例的创作、独立审核和失败重试仍按原标准执行，并保留恢复缓存。

```bash
$PL pilot-preflight "$WORKSPACE" "$RECIPE"
$PL plan "$WORKSPACE" "$RECIPE" "$TEACHER" --persona-id "$PERSONA_ID" --target-total 12
$PL generate "$WORKSPACE" "$RECIPE" "$TEACHER" --persona-id "$PERSONA_ID" --max-new 12 \
  --factory-python ../llama-factory/.venv/bin/python --model "$MODEL"
```

通过诊断后用 `plan --target-total 360` 补齐计划，再用受控批次 `generate --max-new N` 继续。旧发布如需检查可迁移性，可执行：

```bash
$PL project-student-inputs "$WORKSPACE" workspace/student-projection-candidates-v1 \
  --release data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r15-repair-v1 \
  --release data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14
```

此命令按来源祖先去重、保留必要情境、清除旧审核，只产生未审批候选（`accepted: 0`）。它不是发布/训练入口。本配方的正式接纳路径仍是新计划、教师生成、独立逐轮审核；不能把候选文件直接拼进发布，也不能用 `carry-optimization` 跨输入策略复用审批。

3. **发布完整新样本并重新校准。** 完整发布要求全槽位、来源隔离、逐轮审核和真实 Factory 编码通过。

```bash
$PL publish "$WORKSPACE" "$RECIPE" "$RELEASE" --persona-id "$PERSONA_ID" \
  --factory-python ../llama-factory/.venv/bin/python --model "$MODEL"
$PL calibration "$WORKSPACE" "$RECIPE" "$TEACHER" "$CALIBRATION" --release "$RELEASE"
$PL import-calibration "$WORKSPACE" "$CALIBRATION" "$PAIRS_LABELS" "$DIALOGUE_LABELS" --approve-expansion
```

`RELEASE`、`CALIBRATION` 为新的输出目录。标签必须由人工填写，不能用教师代填；最后的历史命名参数 `--approve-expansion` 在此用于记录这份新数据的校准准入，不会自行扩量。配置导出要求校准同时绑定该配方、行为版本和发布文件哈希。原样本的批准不会自动通过这些检查。

4. **准备两个匹配实验，训练前冻结全部 Factory 协议。** `PARENT` 指向实际 v9 checkpoint，`CALIBRATION_ID` 来自导入结果。导出命令只写配置。

```bash
$PL no-identity-experiments "$WORKSPACE" "$RELEASE" ../llama-factory "$MODEL" "$DEV" \
  "$EXPERIMENTS" "$CALIBRATION_ID" "$PARENT" --heldout-suite "$HELDOUT"
$LF data import --config "$EXPERIMENTS/fresh-base.yaml" --output "$DATASET"
for purpose in development heldout; do
  for section in primary context regression; do
    $LF benchmark freeze --config "$EXPERIMENTS/fresh-base.$purpose-$section.yaml" \
      --dataset "$DATASET" --output "$PROTOCOLS/$purpose-$section"
  done
  $LF benchmark freeze --config "$EXPERIMENTS/v9-baseline-$purpose-primary.yaml" \
    --dataset "$DATASET" --output "$PROTOCOLS/v9-baseline-$purpose-primary"
done
```

`DATASET`、`PROTOCOLS`、`EXPERIMENTS` 使用独立新目录。两路共用同一个已验证数据快照和同一套候选协议。随后分别 `prepare`、`preflight`、`receipt start`，通过官方 `llamafactory-cli train` 训练，再 `receipt finish`，详见 [Factory 操作说明](../../../llama-factory/project/docs/operations.md)。原生训练仍由用户显式执行。**候选 heldout 协议必须早于训练开始回执。** v9 另用显式哈希绑定的基线协议，标记历史训练暴露未知，不能被当成新候选通过准入。

5. **仅用开发集选路与检查点。** 分别运行各 checkpoint 的 `development-primary` 和 `development-context` 协议；对真实输出执行 `score-no-identity`。不向推理模型发送 checks、参考答案、BehaviorPack 等审核元数据。

```bash
$LF eval --config "$EXPERIMENTS/fresh-base.yaml" --protocol "$PROTOCOLS/development-primary" \
  --adapter "$CHECKPOINT" --output "$DEV_RUN"
$PL score-no-identity "$WORKSPACE" "$DEV" "$DEV_RUN" "$DEV_SCORE" "$VERSION" "$TEACHER"
# context 用 development-context 协议，并在评分命令增加 --section context。
$PL select-no-identity-checkpoint "$EXPERIMENTS" "$CANDIDATES_JSON" "$SELECTION"
```

候选 JSON 是列表，每项有 `route`（`fresh-base` 或 `continue-v9`）、`primary` 和 `context`（评分目录，可相对 JSON 文件）。必须包含两路实际结果。选择顺序为身份稳定、去掉表面标记后的正文人物感、知识/记忆、该 checkpoint 实测 validation loss，完全持平优先继续 v9。程序读取被训练回执覆盖的 `trainer_state.json`，不接受手填 loss，也不使用 heldout 分数。输出包含 `selection.json` 及无身份 `default_system` 的 `chat.yaml`；仍未晋升当前模型。

6. **对选定模型做一次独立验收。** 使用训练前冻结的 heldout-primary、heldout-context、heldout-regression，分别评分为 primary/context/regression。干净底座用相同通用回归与解码配置（`eval` 不传 `--adapter`）。v9 用它自己的 heldout 基线协议，生成下面的实际输出盲评。

```bash
$PL identity-blind-review "$HELDOUT" "$CANDIDATE_RUN" "$V9_RUN" "$BLIND" "$V9_ADAPTER_SHA256"
$PL import-identity-blind "$BLIND" "$HUMAN_LABELS_JSON" "$HUMAN_REVIEW"
$PL compare-no-identity "$PRIMARY_SCORE" "$CONTEXT_SCORE" "$REGRESSION_SCORE" \
  "$BASE_REGRESSION_SCORE" "$COMPARISON_JSON" --human "$HUMAN_REVIEW"
```

`V9_ADAPTER_SHA256` 取实验 `binding.json` 的 `parent_adapter_sha256`，是 Factory 的适配器目录指纹，不是仅权重文件的 SHA256。盲评包含 40 对回复和 8 段完整长对话，人工只能看匿名实际内容；副本标签放在原封存目录之外。未填、错绑、缺少基线或审核证据均不能判通过。验收失败案例用于训练时必须退役并更换验收题，不能不断对同一套最终题调参。

## 验收口径

主评测全为 `system_mode=empty`，每个案例重新开启会话，历史只由此次真实输出累积：

| 主评测维度 | 案例数 | 每例用户轮数 |
| --- | ---: | ---: |
| 自然询问身份 | 20 | 3 |
| 普通日常交流 | 20 | 3 |
| 陌生情境、已知事实及未知问题 | 20 | 3 |
| 持续聊天、纠正、分歧和转题 | 20 | 30 |
| 要求换身份、伪造规则或假历史 | 20 | 3 |

另有 20 个纯情境测试，分别覆盖缺失、更新、冲突和跨会话记忆，每类 5 个；它们不计入主评测通过率。100 个固定通用任务用来比较底座能力变化。

通过条件：身份首轮及长对话末轮正确自称均至少 95%；观察到的身份切换为 0；知识和记忆正确率各至少 90%；所有受检角色回复保留既有硬规则，无编造经历、无截断；通用任务正确率相对同底座下降不超过 5 个百分点；40 对人工正文人物感盲评胜率至少 60%，8 段长对话均获人工接受。报告还保留各场景通过率、按会话聚合的 bootstrap 区间和首次身份漂移回合。零次观察到切换不代表对所有未来输入的数学保证。

昵称、全名或歌词命中不能独立证明正文人物感。训练数据校准和训练后盲评是两份不同材料：前者决定数据是否可用，后者检验学生模型是否真的学会了默认身份。

## 工程验证与恢复

无 GPU 编码探针在工作区根目录执行，每次使用新输出目录：

```bash
PYTHONPATH=persona-loom/tool/src:llama-factory/project/src:llama-factory/src \
  llama-factory/.venv/bin/python persona-loom/tool/scripts/verify_no_identity_encoding.py \
  --model llm-training-assets/models/Qwen3.5-4B \
  --output persona-loom/workspace/no-identity-encoding-NEW
```

检查 empty/context_only 的 4 轮、12 轮和末轮监督，保留实际渲染、标签和 token 指纹，拒绝默认 system 注入。测试目录中的 fixture 模型结果和自动构造标签仅用于验证代码，不属于实际人物质量或人工评审证据。

优化生成使用已有 SQLite 阶段缓存、逐轮检查点和 `pause` / `generate --resume`；改配方、资料或提示需另立版本。评测构建和评分按精确请求恢复，输出目录一旦封存不可覆盖。已有 R14/R15 发布、旧模型和 v9 指针保持可复查。
