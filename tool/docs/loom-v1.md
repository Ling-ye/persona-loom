# PersonaLoom 新流水线

本文保留首版 `short` 身份提示与 120 段试样流程。新的默认身份目标请使用 [no_identity_v1：教师、学生与无提示验收](no-identity-training.md)，首轮为 300/60；不要把本页历史短提示评测当成新方案的验收。

本次提供可运行的数据工程与训练接入。120 段试样、40 组人工校准、正式扩量、GPU 预检与新模型训练是后续执行阶段；工程测试不能替代这些阶段。

## 入口与分工

在 PersonaLoom 根目录执行：

```bash
.venv/bin/python -m pip install --no-deps -e ./tool
.venv/bin/persona-loom --help
```

未刷新 console script 时使用 `.venv/bin/python -m persona_data.loom.cli`；旧 CLI 的 `persona-data loom` 指向同一实现。历史命令保留读取、导出及兼容。新流程完成试样与模型验收后再撤下旧生成入口。

| 模块 | 责任 |
|---|---|
| contracts / context | 核心对象、agent 输入与共享渲染器 |
| store / teacher | 不可变对象、恢复、请求与原始结果 |
| legacy / ingest | 只读迁移、有原文定位的新证据包 |
| planning / generation | 情境、逐轮交互与独立审核 |
| segmentation / release | 因果分段、监督目标、隔离和发布 |
| calibration | 同前缀匿名比较、人工标签 |
| training / evaluation / repair | Factory 接入、实际输出评测与失败回流 |

## 材料和历史资产

```bash
.venv/bin/persona-loom import-legacy workspace/loom-v2 data/Isekaijoucho
```

旧数据库用 `mode=ro&immutable=1` 打开，前后核对整体哈希。新状态写入 `workspace/loom-v2/loom.sqlite`。同版本重复导入幂等；修改提取逻辑后要新建工作目录/版本，禁止覆写已有对象。

最终迁移保留 503 条证据和 86 个互动片段。40 个片段有原文确认的提问，其中旧字段 20 个、新恢复 20 个；剩余 46 个保留缺口。自动字幕和未确认说话人不能直接成为合格表达数据。新材料用 `ingest WORKSPACE PACKAGE.json` 导入，格式由 `SourcePackage` 定义；文本、哈希、偏移、说话人、衍生链必须一致。字幕人工核查记录放在 `human_verification`，原字幕标记仍保留。

`legacy-assets.jsonl` 是旧资产标签目录；`behavior-packs.jsonl` 分别登记可核实的历史规则。`partially_known`/`unknown` 不等于历史样本已满足新强制规则。歌词属于作品素材，不作为本人经历。

## 计划、生成、审核

```bash
.venv/bin/persona-loom plan workspace/loom-v2 tool/configs/loom-pilot.yaml \
  tool/configs/isekaijoucho-v5.yaml
.venv/bin/persona-loom generate workspace/loom-v2 tool/configs/loom-pilot.yaml \
  tool/configs/isekaijoucho-v5.yaml
.venv/bin/persona-loom status workspace/loom-v2
```

沿用现有教师 `gpt-5.6-sol / xhigh` 和工具禁用的 Codex CLI 后端。提示、模型、参数、输出有哈希记录；阶段支持恢复，改变配置会产生新缓存键。`plan --limit 12`、`generate --plan-id ID` 用于小批检查，不会把不足数量报告为完整。

用户模拟器只看自己的设定和实际历史；角色生成器看证据与规则；审核器单独调用，不接收生成器自评。同源审核明确标记。事实失败不能被风格分抵消。未来记忆计划会被单独拒绝和重试。

原互动先单独翻译，再定制改写，转换链可追踪。公开经历必须有证据，模拟反应不回写本人档案。首版每个受监督回复要求正文自称“ヰヰ”、可辨认歌词、公开经历、两个不同特征且一个有辨识度；语义歌词审核不等于精确结尾匹配。

试样目标 100 train + 20 validation；正式配方 3000 + 300。初始条数只是预算，应根据试样正文 token 平均长度校准：

```bash
.venv/bin/persona-loom calibrate-mixture PILOT_RELEASE tool/configs/loom-sft.yaml \
  workspace/loom-v2/sft-calibrated.yaml custom_strict_v1-sft-calibrated
```

试样缺少类别会阻止配比校准。发布时仍报告真实正文 token 分布和偏差，歌词另计；不能通过重复改写补足材料缺口。

## 上下文、监督与发布

见 [agent 契约](loom-agent-contract.md)。训练和 Factory 跨会话评测共用 `render()`。普通样本监督所有合格回复；修复样本只监督修复目标；任意目标集合导出为 masked prefixes，system/user 和错误历史不参与损失。

SFT 的训练单位是一段有完整上下文的会话：`system → user₁ → assistant₁ → user₂ → assistant₂ → …`。
后续回复通过因果注意力读取此前用户和角色消息；普通数据显式设置 `mask_history: false`，
所有 assistant 回合参与损失。只监督修复目标时，前面的回复仍是输入上下文，标签被屏蔽。
推理端也必须传入已经发生的消息；跨会话则通过 agent 契约提供当时可用的记忆。

试样和正式配方均按对话数配置 20% 单轮、60% 2–6 轮、20% 7–12 轮。
多轮情境覆盖补充信息、更正、反驳、目标改变和话题切换，后续用户消息依据角色的实际上一条回复生成。
`statistics.json` 的 `multi_turn_supervision` 分别统计各划分的轮数分布、受监督回复、
带历史的受监督回复（`supervised_continuations`）、仅作历史的回复和实际导出序列长度。
分段或选择监督目标后的分布也会报告；如果配方要求多轮，而某个训练/开发划分没有带历史的监督目标，
`experiments` 会拒绝生成配置。比例仍需用发布统计核对，不能由计划比例推定已达标。

实际 Factory 编码验证可从工作区根目录复现（每次使用新的输出目录）：

```bash
PYTHONPATH=persona-loom/tool/src:llama-factory/project/src \
  llama-factory/.venv/bin/python persona-loom/tool/scripts/verify_loom_multiturn.py \
  --model llm-training-assets/models/Qwen3.5-4B \
  --output persona-loom/workspace/loom-verification/multiturn-sft-v2
```

验证包含 4 轮、12 轮全回复监督，以及 4 轮仅末尾修复监督；检查真实训练文件中的标签、
历史输入保留和早期序列前缀不随后续回合改变。工程探针不进入角色数据集，也不代表新模型已具备这些能力。

```bash
.venv/bin/persona-loom publish workspace/loom-v2 tool/configs/loom-pilot.yaml RELEASE \
  --factory-python ../llama-factory/.venv/bin/python \
  --model ../llm-training-assets/models/Qwen3.5-4B
.venv/bin/persona-loom verify RELEASE
.venv/bin/persona-loom factory-audit RELEASE ../llm-training-assets/models/Qwen3.5-4B \
  ENCODED_OUTPUT ../llama-factory/.venv/bin/python
```

发布先写临时目录再原子改名，禁止覆盖。manifest 保存哈希、数量、缺口、规则/画像/配方指纹和审核状态。候选数据不是 training-ready。正文与歌词分段计 token、不计特殊 token；实际监督标签由 Factory 另行核对。

`segment WORKSPACE DIALOGUES FACTORY_PYTHON MODEL OUTPUT TEACHER_CONFIG` 对超长会话产生新候选。记忆选择器只能看到此前发生的消息，选择原文片段组成记忆，不看未来回复；分段重新审核，用 `publish ... --records OUTPUT` 发布独立版本。单轮加记忆仍超长则报错，必须重新设计配方。

## 人工校准

```bash
.venv/bin/persona-loom calibration workspace/loom-v2 tool/configs/loom-pilot.yaml \
  tool/configs/isekaijoucho-v5.yaml CALIBRATION_BUNDLE
```

至少 40 个合格对话、8 个多轮对话才生成校准包；目标仍是 120 段，少量样本不等于完整试样。`review.html` 提供匿名阅读；在 `blind-pairs.jsonl` 副本填写 A/B/tie/neither 和理由，在 `multi-turn.jsonl` 副本填写 accepted 与理由。`private-mapping.jsonl` 仅用于导入和统计。

```bash
.venv/bin/persona-loom import-calibration workspace/loom-v2 CALIBRATION_BUNDLE \
  HUMAN_PAIRS.jsonl HUMAN_MULTI.jsonl --approve-expansion
```

导入验证候选内容未变，保存人工与自动标签、一致率和来源。人工拒绝不会被自动评分覆盖。`--approve-expansion` 是人工阅读后的决定，不能代替用户自动填写。不同 BehaviorPack 不能借用校准。

## Factory 训练与 DPO

```bash
.venv/bin/persona-loom experiments workspace/loom-v2 RELEASE ../llama-factory \
  ../llm-training-assets/models/Qwen3.5-4B SUITE CONFIG_OUTPUT CALIBRATION_ID
```

完整发布及对应规则的人工校准通过后才能生成正式配置。SFT 从干净基座开始：4-bit QLoRA、BF16、rank 16/alpha 32/dropout .05、4096、batch 1/accum 16、seed 42；学习率 5e-5 与 1e-4，最多 2 epoch，每 epoch 保存和验证。

在相邻 Factory 工程使用已有入口：

```bash
.venv-tools/bin/lf-tools data import --config EXPERIMENT.yaml --output IMPORTED_DATASET
.venv-tools/bin/lf-tools prepare --config EXPERIMENT.yaml --dataset IMPORTED_DATASET --output PREPARED
.venv-tools/bin/lf-tools preflight --config EXPERIMENT.yaml --prepared PREPARED --output PREFLIGHT
.venv-tools/bin/lf-tools receipt start --prepared PREPARED --preflight PREFLIGHT
.venv/bin/llamafactory-cli train PREPARED/train.yaml
.venv-tools/bin/lf-tools receipt finish --run RUN_DIRECTORY
```

预检用 train/validation 中最长样本执行独立 optimizer step，禁用预检的验证加载；正式训练配置保持验证。显存失败保存诊断，重新设计长度配方并生成独立实验。

DPO 先用 `export-candidates RUN OUTPUT` 从封存的真实 SFT 推理导出候选。同前缀、同 SFT parent、双方均满足定制规则后才标偏好。`preferences` 检查实际输出和 parent，至少 300 train/60 validation。`dpo-experiment` 输出固定参考 SFT 的配置：beta .1、学习率 5e-6、1 epoch。继续走 Factory 导入、标签检查和预检。

## 冻结评测与失败回流

有效套件：`data/Isekaijoucho/evaluation/loom-v1.2/`。四目标各 50 场景、20 场景各 30 轮，共 1150 轮。每轮接模型自己的实际回复；跨会话记忆只引用已发生的指定历史。已知事实要对最终训练发布核对 exposure；v9 的历史暴露未知。

Factory 的工具和 worker 需要导入本地 persona-data 以共用渲染器。可 editable 安装，或运行时设置：

```bash
export PYTHONPATH=/home/lingye/projects/llm-training/persona-loom/tool/src:$PYTHONPATH
```

`lf-tools benchmark freeze` / `lf-tools eval` 负责模型推理。short/full 分别冻结，模型比较必须同协议。`persona-loom score-run` 审核实际输出；`compare` 汇总四目标、分组 bootstrap 区间、定制规则、首次失守与失败分类。

匿名人物胜率和通用基准结果必须来自实际对比/基准运行，不能由单模型风格分推算。缺少结果时验收保持 pending。门槛：人物胜率 ≥60%、事实与记忆 ≥90%、通用任务下降 ≤5 个百分点、强制定制逐轮全通过。

`repair` 验证实际失败前缀，只监督末尾修复。案例进入修复尝试即退出独立评测；用于偏好训练的案例也会退休，需要重新冻结新测试。

## 本轮状态

见 `data/Isekaijoucho/loom-delivery-v1/status.json`。已验证真实教师单轮/多轮、独立审核、缓存恢复、实际 tokenizer 和 Factory 标签桥。尚未完成 120 段试样、40+8 人工校准、正式训练和全量模型对比。没有替用户填写人工标签。
