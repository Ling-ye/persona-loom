# 120 段试样：pilot v2

本页记录 R14/R15 的历史数据与校准，不改写旧发布。新的无身份提示 300/60 首轮方案、教师资料与学生输入分离、独立评测及训练流程见 [no_identity_v1](no-identity-training.md)。旧审批不自动转移到移除身份指令后的样本。

## 当前入口：R14

2026-10-21 已发布完整 120 段试样，目录为 `data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14/`。全部通过逐轮自动审核及真实 Factory 标签验证：96 段多轮、541 个监督回复，其中 421 个是承接回复；system/user 被屏蔽，序列长度为 236–2491 token，没有截断或分段。不可变发布仍保留当时的等待人工校准状态；用户随后完成了 40 组比较和 8 段抽查的选择，另存为下面的人工作业，不改写发布。尚未进行 GPU 训练。

| 划分 | 对话 | 单轮 | 2–6 轮 | 7–12 轮 | 监督回复 |
|---|---:|---:|---:|---:|---:|
| 训练 | 100 | 20 | 60 | 20 | 448 |
| 开发 | 20 | 4 | 12 | 4 | 93 |

24 段新互动的人工确认仍绑定原材料哈希，来自 6 个独立视频（训练 4 个来源、开发 2 个来源）。48 段试样使用这些互动，其中原始互动对齐 12 段；每个互动最多支持 3 个情境。来源、事件及派生关系的 481 个分组没有跨划分冲突，冻结评测保留项未进入生成。发布独立核验见 `data/Isekaijoucho/pilot-v2/publication-qa-r14-v1.json`。

按全部 120 段的受监督正文 token 统计，原始互动对齐 19.81%、知识 16.25%、新情境反应 31.10%、记忆关系 23.19%、通用任务 9.65%。知识比例低于目标 3.75 个百分点，记忆关系高于目标 3.19 个百分点；不通过重复改写凑比例，歌词另计。

原始校准包包含 40 组匿名比较及 8 段多轮抽查，入口是 `data/Isekaijoucho/pilot-v2/calibration-r14-v2/review.html`，页面中的初始标签保持未填写；用户的真实答案单独保存于下述反馈目录。比较按五类任务分为 8、8、12、8、4 组，双方使用同一历史；抽查为 4 段 2–6 轮与 4 段 7–12 轮。最终交付核验见 `data/Isekaijoucho/pilot-v2/delivery-qa-r14-v1.json`。另在 `calibration-audit-r14-v2/` 归档 130 次原始调用、47 条候选（包含拒绝记录）、审核来源与精确校准代码，文件均有哈希。

### 人工选择已收录：human-calibration-r14-v1

用户提供了桌面的 `review-draft.json`。48 项选择全部存在，完整绑定 R14 校准包和发布哈希；原始文件逐字节保存于 `data/Isekaijoucho/pilot-v2/human-calibration-r14-v1/`。其中备选回复胜出 26 组、原回复胜出 13 组、相当 1 组，多轮抽查 8/8 通过。文字理由均未填写，保持缺失，不由模型代填。选择可用于量化偏好分析；严格标签导入和扩量审批仍是独立步骤。

旧自动评委与人工选择一致 15/40（37.5%，Wilson 95% 区间约 24.2%–53.0%）。分项和逐例差异见该目录的 `report.json` 与 `cases.jsonl`。这比较的是两种合成候选，不是 SFT 模型胜率。39 组明确偏好中，首选正文平均 132.74 字符，另一候选 110.08 字符（移除已标注歌词和昵称）；不能据此把简短或冗长当作人物感的替代指标。

检查原始调用发现：40 次旧比较都没有提供歌曲、互动片段与风格参照。生成和独立资格审核使用过这些资料，但比较评委看不到，导致部分歌词与真实互动被判为无据。`judge_pair` 已与资格审核对齐，增加这些原始资料、关系记忆上下文和行为包；比较仍检查事实与规则。`calibration-rejudge-r14-v2` 已独立重评同一 40 组，一致 13/40（32.5%）：补齐资料没有解决人物感偏差，这个负结果完整保留。原匿名包与人工选择不变；这版模型调用仅接收原比较与资料，人工选择在调用完成后才用于统计。

`human_preferences_v1` 再使用其它训练样本中的人工偏好作为比较示例。36 组明确的训练偏好可作候选池，3 组开发偏好始终只作评测；相当的那组不作偏好示例。每次还排除当前样本、共享来源/事件分组及同情境家族，按 seed 42 选至多 4 个示例。只重排示例 A/B 位置来平衡展示标签，保留用户实际选中的正文；模型不接收当前目标的人工答案，也不接收杜撰的人工理由。

开发筛选计划已在请求开始前保存为 `calibration-preference-trial-r14-v1.json`。先评固定 12 组，覆盖类别与长度；至少一致 7/12，且比这同一 12 组的完整资料评委多对 2 组，才继续至 40。未通过就保留 12 组诊断并停止，不标为完整 40 组报告。这是控制开发试验的筛选规则，不是统计显著性结论、训练验收或扩量审批。

实测偏好版一致 6/12，同组完整资料基线为 4/12；达到多对两组的条件，但没有达到 7/12，因此按计划停止。全部 12 次调用、检查点及精确代码保存在 `calibration-preference-screen-r14-v1/`；没有创建完整 40 组的偏好报告目录，没有改变筛选条件。独立交付检查见 `feedback-use-qa-r14-v1/report.json`，逐次验证了材料齐备、人工答案未泄露、示例只来自训练且不共享来源/家族、候选正文和 SFT 监督不变。

此阶段历史状态为 `awaiting_targeted_style_feedback`。用户随后已回答两处训练案例的原因，见下一节；40 组选项与 8 段通过结果全部保留，不要求重做选择，也不把模型推测写成人工理由。正式扩量和 GPU 训练尚未启动。

```bash
# 直接使用完成选择的草稿；未填写的理由原样保留，结果不构成扩量审批。
.venv/bin/persona-loom analyze-calibration-draft workspace/loom-pilot-v2-r14 \
  data/Isekaijoucho/pilot-v2/calibration-r14-v2 /path/to/review-draft.json \
  data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14 \
  NEW_FEEDBACK_DIRECTORY

# 每次最多新评四组；已完成检查点复用，未满 40 组不创建完整报告目录。
.venv/bin/persona-loom rejudge-calibration workspace/loom-pilot-v2-r14 \
  data/Isekaijoucho/pilot-v2/calibration-r14-v2 \
  data/Isekaijoucho/pilot-v2/human-calibration-r14-v1 \
  data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14 \
  data/Isekaijoucho/pilot-v2/calibration-rejudge-r14-v2 \
  --max-new 4 --concurrency 2 --max-inflight 2
```

偏好版使用上述 `rejudge-calibration` 命令，增加 `--strategy human_preferences_v1`，输出目录改为 `calibration-rejudge-r14-preferences-v1`。不得在旧诊断目录中覆盖或混入偏好版结果。

新入口校验草稿完整绑定、重复 JSON 键、48 项选择、标签类型、原始候选、同一历史以及发布文件哈希。反馈单独存为 `calibration_feedback`，不混入已接受训练数据、人工通过记录或已批准校准。严格导入另外修复了把 `null`、数字等转成文字理由的问题。源码测试为 809 通过、12 跳过；不会因缺失理由而丢弃真实选择，也不会把选择当作已经完成全部审批。

### 两条解释已应用：R15 软审美版本

用户补充原话为“1.提到了具体的歌曲作品2.比较优美有文学性”。`human-explanation-input-r14-v1/` 保存这条消息、两个案例对应的原话以及仅增加两条理由的派生草稿，`human-calibration-r14-v2/` 重新核验完整绑定。原始桌面文件和 V1 反馈保持原样；40 组选项、8 段抽查都未改变，另外 46 处文字理由仍缺失，不补写，也不要求为了分析而补齐。

`user-style-artistic-v1/profile.json` 将用户审美与人物事实分开。`user_statement` 是原话，`guidance` 明确标为实现解释：适合且有依据时联系具体歌曲、作品及创作细节，并偏好优美、有文学性的中文表达；允许朴素直答，不增加每轮报歌名或堆意象的硬规则。昵称、歌词、公开经历及强化特征要求均保留。新的 `BehaviorPack` ID 为 `custom_strict_v1-artistic_v1`，嵌入独立 `user_style`；旧包未设置此字段时，序列化和内容哈希保持原值。

生成与校准备选提示读取这份档案。逐轮审核新增单独的 `user_custom_style`，分别记录作品联系和文学表达的适配情况；无必要联系作品或适合朴素表达不直接构成拒绝。事实、记忆、规则、回应性仍是原有硬门槛，正文人物感仍对照本人原文；优美表达不能抵消事实错误。

`fork-user-style` 只允许修改规则版本 ID 和软审美档案，拒绝改变自称、歌曲库、经历或特征等硬约束。复用经过审核的场景、证据选择及关系输入，重新生成对话和逐轮意见，不继承旧对话的通过结论。独立工作区为 `workspace/loom-pilot-v2-r15`，配方为 `tool/configs/loom-pilot-v2-r15.yaml`；新的运行指纹绑定档案及实现文件，旧 R14 发布不改写。12 段预跑固定覆盖五类、三种长度和 12 轮长对话。

`user_criteria_v1` 评审只读取这两项通用偏好，不读取人工 A/B 答案、解释案例的候选正文或案例 ID。严格排除两处解释案例的全部来源分组及情境家族后，40 组只剩 6 组可用于开发检查，包含全部 3 组开发比较；不放松隔离来凑 12 组。试验计划在请求前固定。新标准一致 4/6，同组完整资料基线一致 2/6；其中开发组为 1/3。区间很宽，所有选项之前也已检查过，这不是新独立测试、人物还原胜率或扩量通过证明。完整请求和精确代码见 `calibration-user-criteria-r14-v1/`。

新教师调用曾被自动审批以缺少本批外发授权为由拒绝，未换通道重试。请求预览保存在 `teacher-request-preview-r15-v1/`，用户随后明确回答“授权这批教师调用，继续试样”；授权绑定预览与冻结计划，见 `teacher-authorization-r15-v1/`。本批范围是 6 组开发检查及 12 段新候选的生成、有限重试和审核。

```bash
# 已执行的版本化操作；现有对象和目录均不能覆盖。
.venv/bin/persona-loom register workspace/loom-pilot-v2-r15 behavior \
  data/Isekaijoucho/pilot-v2/user-style-artistic-v1/behavior-pack.json
.venv/bin/persona-loom fork-user-style workspace/loom-pilot-v2-r15 \
  tool/configs/loom-pilot-v2-r14.yaml tool/configs/loom-pilot-v2-r15.yaml \
  tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  --persona-id isekaijoucho-pilot-v2-d70a058c897b

.venv/bin/persona-loom rejudge-calibration workspace/loom-pilot-v2-r15 \
  data/Isekaijoucho/pilot-v2/calibration-r14-v2 \
  data/Isekaijoucho/pilot-v2/human-calibration-r14-v2 \
  data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14 NEW_DIAGNOSTIC_DIRECTORY \
  --strategy user_criteria_v1 \
  --style-profile data/Isekaijoucho/pilot-v2/user-style-artistic-v1/profile.json \
  --max-new 6 --concurrency 2 --max-inflight 2
```

R15 是新的诊断版本，预跑目标为 12，原配方的完整目标仍是 120。未达到全部配额时不发布成完整数据集，也不替换 R14；新的诊断结果和真实 Factory 标签写入独立目录，最终状态以 `status.json` 为准。新增测试覆盖原哈希兼容、真实理由绑定、开发理由禁入、来源/家族排除、提示中目标答案屏蔽、软档案分叉及不放松事实规则。全套源码测试 820 通过、12 跳过，Ruff 通过。

R15 首批现已完成：12 段包含 10 段多轮、60 个合格 assistant 目标，训练 11 段、开发 1 段；五类情境及 1–12 轮均有覆盖。这是固定诊断序列的数量，不是完整 100/20 配额。逐轮审核和真实 Factory 标签均通过，实际长度 240–2247 token，全部回复受监督，system/user 被屏蔽，没有截断。结果见 `user-style-delivery-r15-v1.json`，正文、原始生成调用、拒绝、局部重做、逐轮意见和精确实现保存在 `user-style-probe-r15-v1/`。

本批有两次质量拒绝、零次流水线技术失败：12 轮对话后半段重复背景回顾，8 轮通用任务重复作品资料收尾。分别保留前 4、5 个通过的回复，重做首个失败回合及后续用户/角色消息，再整段复审；最终普通样本仍监督全部 60 个回复。合计保留 9 个回复，相比两次都整段重生成，避免 18 次用户/角色生成请求。没有修改提示、降低审核门槛或超出每槽三次语义预算。

归档器原来按对象正文筛选，漏掉了只以 SQLite 对象主键关联的审核凭据。`user-style-probe-receipts-r15-v1/` 按主键补充导出，保存 14 次逐轮意见、对应原调用及已复用规划的来源指针；不修改原档案、不生成新意见。最终交付核验在 `user-style-probe-qa-r15-v1/`：逐一检查 60 个角色调用与 48 个后续用户调用的实际前缀和原始输出、标签、版本、文件哈希及旧发布不变。

本批生成墙钟 83.0 分钟，142 次新教师请求，包括角色 71、用户 57、审核 14 次；局部重做的拒绝分支包含在内。角色请求中位 74.18 秒、用户 39.24 秒、审核 94.66 秒。角色提示字符相对未压缩输入减少 28.19%，两路并发；`user-style-throughput-r15-v1.json` 保留原始统计口径。历史调用时延不用于宣称严格加速倍数。

单独的软审美意见共 60 条，评委将 57 条标为文学表达自然、3 条标为朴素但适合任务。这些与正文风格、事实和连贯性分别记录，仍是同源自动意见。用户选择已完整保留，但六组开发检查不足以证明人物感评委可靠，尤其开发三组仅一致一组。因此没有自动批准正式扩量或 GPU 训练，也没有把本批称为完整 R15 120 段发布。当前没有运行中的生成进程。

### 校准包与历史构建命令

页面支持填写判断和理由；中途用“保存草稿文件”，可用“导入草稿或标签”恢复。完成各部分后分别点“导出此部分审核结果”，得到 `blind-pairs-labels.jsonl` 与 `multi-turn-labels.jsonl`。原校准包保持不变，标签保存在单独文件中。严格 CLI 导入会拒绝改过正文、缺失、重复或未填写完整的结果；选择型草稿使用上面的分析入口，不伪装为完整的严格标签。

此前日记和邀请任务暴露的成品范围问题已补入校准候选提示：区分角色与用户经历、保持成品字数与语气、避免无关附言。该更新在首个真实校准候选生成前完成，校准代码哈希单独绑定，不改变生成试样的运行指纹。

校准 V1 的首批保留了 1 组完整比较，另一组连续三次因标注关系不一致被拒绝：正文的独立审核全部通过，但模型单独声明的辨识特征使用了与特征列表不同的描述。诊断及旧代码存入 `data/Isekaijoucho/pilot-v2/calibration-r14-v1-diagnostic/`。V2 只把已声明的辨识特征纳入列表，且原列表必须已达到最低特征数量；不补不存在的特征、不改正文，仍执行原独立审核及所有硬门槛。原始调用与规范化注释分别保留并绑定哈希。实际失败候选的第一个原文经缓存重放后全部通过，新增教师调用为 0。完整校准包改用独立目录 `calibration-r14-v2`；已完成比较可通过未变的子步骤缓存重放，旧检查点不覆盖。

本次恢复从 82 段接续至 120 段，保持同一生成指纹和 `gpt-6.1-sol / high` 教师，保留原有语义尝试预算与逐轮检查点。两路恢复后另做 4 个情境的四路容量试跑；并发参数逐次写入执行凭据，不改变情境、审核或训练契约。旧启动时的数量只是快照。

`calibration` 现支持 `--concurrency`、`--max-inflight`、`--resume`、`--max-new`，使用与生成相同的单写者协调器及总请求上限。每组的另一候选、独立资格审核和匿名评审按顺序执行；组与组之间并行。完整比较组保存为检查点，绑定最终发布、原对话、教师和校准代码版本。`--max-new` 限制本次新处理的比较组数量，已完成组不重复调用；进度保存在工作区的 `*-calibration-progress.json`。满 40 组之前返回 `incomplete`，不生成完整 HTML 包。技术失败独立记录并有限重试，结果按固定 seed 排序，人工判断与理由初始均为空。历史未优化配方继续使用串行入口。

```bash
# 以下为构建时的命令。当前包已存在，禁止覆盖。
# 必须先完成 120 段发布；不能与生成同时写同一工作区。
.venv/bin/persona-loom calibration workspace/loom-pilot-v2-r14 \
  tool/configs/loom-pilot-v2-r14.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  data/Isekaijoucho/pilot-v2/calibration-r14-v2 \
  --release data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14 \
  --concurrency 2 --max-inflight 2 --max-new 4
```

完成人工标注后的导入命令如下。先核对返回的校准一致性与多轮抽查结果，再决定扩量；此命令不自动批准扩量。

```bash
.venv/bin/persona-loom import-calibration workspace/loom-pilot-v2-r14 \
  data/Isekaijoucho/pilot-v2/calibration-r14-v2 \
  /path/to/blind-pairs-labels.jsonl /path/to/multi-turn-labels.jsonl
```

并发校准、暂停续跑、分批累计、技术重试、比较组顺序、标注引用规范化与原有硬门槛通过全套测试（767 通过、12 跳过）。本次合成审核页的浏览器实测被 `file:` URL 安全策略阻止，没有通过换协议或其他浏览器绕过。该项在交付报告中独立记录，不把静态页面检查或标签导入测试写成浏览器实测。

四路试跑的 4 段均合格，累计 88 段真实 Factory 验证通过，但出现过一次后端失败和自动降载；后续两路运行也记录过同类后端失败。因此本次续跑按每批最多 4 个情境、批内最多 2 个请求执行，并在每批结束检查暂停、技术重试预算及熔断状态。容量降载影响限制在当前小批；有降载的批次完成后冷却 15 秒，再检查下一批。技术预算用尽或用户暂停时停止整个流程，不自动续跑失败批次。

工作区为 `workspace/loom-pilot-v2-r14`，配方为 `tool/configs/loom-pilot-v2-r14.yaml`。R14 的生成引擎相对 R13 只修改 `execution.py`：在协调线程访问编码器或存储时收到 Ctrl+C，也会登记持久暂停并排空待保存操作；被中断的编码器不会再接收其他对话，避免把尚未读取的结果误用于下一条。显式恢复时新建协调器和编码器。新增校准编排以自己的代码哈希绑定最终发布，不改变 R14 的生成指纹。建议日常使用 `pause` 命令，让在途教师请求自然完成。

R13 新生成的 12 段全部通过逐轮审核和真实 Factory 标签检查，然后接续 R11 的另外 57 段。R14 对这 69 段执行相同审核请求的缓存重放与确定性验证，正文、标注和监督范围未改，新增教师调用为 0。两版都通过 12、24、60 段里程碑；对应监督回复为 60、102、276 个，来源隔离冲突为 0。R14 不是重新生成了 69 段，旧版拒绝记录、原始调用和继承链仍保留。

R13 的独立实测记录在 `data/Isekaijoucho/pilot-v2/optimization-r13-benchmark-v1/`：

| 指标 | 实测 |
|---|---:|
| 新合格逻辑对话 / 监督回复 | 12 / 60 |
| 批次墙钟时间 | 64.6 分钟 |
| 141 次真实教师请求的累计耗时 | 124.4 分钟 |
| 请求并发峰值 | 2 |
| 本批角色提示字符缩减 | 26.9% |
| 真实训练序列长度 | 236–2213 token |
| 质量拒绝 / 技术失败 | 2 / 0 |

累计请求耗时与墙钟时间说明请求确实并行执行，不能当作在相同服务负载下测得的加速倍数。两次局部重做分别保留 2 和 5 个已通过回复，从首个失败回合重做后续并整段复审；相比这两次都整段重做，少需 14 次用户/角色生成请求。第二次重做后 8 轮全部通过，最终普通样本仍监督全部回复。

```bash
# 先查看状态。若已有生成或校准进程，不要另起一个写同一工作区。
.venv/bin/persona-loom status workspace/loom-pilot-v2-r14 --recipe tool/configs/loom-pilot-v2-r14.yaml
.venv/bin/persona-loom throughput-report workspace/loom-pilot-v2-r14 tool/configs/loom-pilot-v2-r14.yaml

# 以下为当时的分批续跑用法。当前 120 段已发布，不需要再次生成。
# 每次只处理最多 4 个未完成逻辑槽位，不以重试凑数。
.venv/bin/persona-loom generate workspace/loom-pilot-v2-r14 \
  tool/configs/loom-pilot-v2-r14.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  --persona-id isekaijoucho-pilot-v2-d70a058c897b --max-new 4 \
  --concurrency 2 --max-inflight 2 \
  --factory-python ../llama-factory/.venv/bin/python \
  --model ../llm-training-assets/models/Qwen3.5-4B

.venv/bin/persona-loom pause workspace/loom-pilot-v2-r14 tool/configs/loom-pilot-v2-r14.yaml
# 暂停后，经用户要求恢复，在 generate 命令中增加 --resume。
```

120 段、40 组和 8 段材料以及交付核验已完成；用户的 48 项选择已收录，具体执行进度见 `status.json` 与 `resume-checkpoint.json`。自动评委明确标为同源，不将其分数当作人工人物感评价。当前工程测试为 809 通过、12 跳过；真实 Factory 已单独验证全部 541 个目标回合、system/user 屏蔽和无截断。浏览器交互自动验收仍受原先的 file URL 策略限制，用户实际完成选择不等于自动浏览器验收通过。

R14 的 7 次局部重做累计保留 18 个已合格回复，相对这些尝试都从头重做，少需 36 次用户/角色生成请求；每次仍整段复审。264 次新角色请求的提示字符总量相对完整渲染减少 31.65%，服务端输入缓存比例为 7.07%。两者统计口径不同，不据此声称同等比例的耗时下降；分用途请求耗时、队列时间与缓存原始统计保存在最终报告。

## R13：生成吞吐优化与实测记录

R11 已保留 69 段合格对话和 120 个审核通过的情境，数据库暂停快照哈希为 `67f37cf4e74e767a5cda80da22ba04b481e34b9dfdb707d8a3b1605dadbfeffb`。R13 使用独立工作区 `workspace/loom-pilot-v2-r13-benchmark` 和配方 `tool/configs/loom-pilot-v2-r13.yaml` 验证优化；情境复用经过原始教师结果、独立规划审核、事实选择及来源链核对，旧对话不计作新生成。教师保持 `gpt-6.1-sol / high`。

R12 诊断在恢复旧失败样本导入入口前停止，保留 1 段已接受对话、7 个逐轮候选检查点及精确引擎快照，见 `data/Isekaijoucho/pilot-v2/optimization-r12-benchmark-v1/`。R13 将新增局部重做放在 `suffix_repair.py`；原 `repair.py` 保持真实模型失败回流的历史契约。两种修复的监督范围分别测试，诊断输出不混入 R13。R11 的 143 条实际角色提示已全部通过无损展开验证，字符总量减少 31.3%；这项离线结果不代表推理耗时下降 31.3%。

实现包括：

- **对话并发**：`--concurrency 2 --max-inflight 2` 同时推进两段独立对话，翻译、用户、角色和审核共用请求上限。每段仍根据上一条实际输出生成下一条用户消息。SQLite 和真实 Factory 编码器只由协调线程访问；不能启动多个 CLI 写同一工作区。
- **无损提示压缩**：相同证据正文只出现一次，引用保留各位置的证据编号。每次渲染验证完整展开后等于原始任务数据。稳定资料置于历史之前，轮数、尝试编号等可变字段置后。完整历史、日文原话、说话人、上下文和限制均保留；不把文本缩短直接等同于耗时或缓存命中提升。
- **局部重做**：根据绑定原候选哈希的逐轮审核找到首个失败回复，保留此前合格回合和触发问题，重做该回复及其后全部用户、角色消息。每次尝试仍计入最多 3 次语义尝试。旧后续用户消息和评语中的细节不会进入重做提示。整段对话必须重新审核，普通 SFT 样本仍监督全部 assistant 回复。
- **逐轮检查与恢复**：每个角色回复完成即保存不可变检查点，再检查昵称、歌词引用、经历引用及特征标注。断点绑定情境、档案和运行指纹；技术失败续跑跳过已完成回合。尚未整体通过审核的前缀只是候选。
- **限流和暂停**：容量错误使当前运行的请求上限降至 1 并冷却，连续技术失败熔断；模型不会自动切换。`pause` 停止接收新请求，已在途请求返回后保存结果。它不是立即杀进程；异常请求仍受教师配置的超时限制。暂停后必须显式 `--resume`。

以下是 R13 基准当时执行的命令，保留用于追溯。当前源码继续生成应使用上面的 R14 入口，不能把修改后的引擎写入旧运行版本。

```bash
# 本工作区已由已核验的暂停快照独立建立。只复用经过审核的情境。
.venv/bin/persona-loom fork-optimization workspace/loom-pilot-v2-r13-benchmark \
  tool/configs/loom-pilot-v2-r11.yaml tool/configs/loom-pilot-v2-r13.yaml \
  tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  --persona-id isekaijoucho-pilot-v2-d70a058c897b

# --max-new 是本次最多处理的不同逻辑槽位；重试不增加该数量。
.venv/bin/persona-loom generate workspace/loom-pilot-v2-r13-benchmark \
  tool/configs/loom-pilot-v2-r13.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  --persona-id isekaijoucho-pilot-v2-d70a058c897b --max-new 12 \
  --concurrency 2 --max-inflight 2 \
  --factory-python ../llama-factory/.venv/bin/python \
  --model ../llm-training-assets/models/Qwen3.5-4B

.venv/bin/persona-loom pause workspace/loom-pilot-v2-r13-benchmark tool/configs/loom-pilot-v2-r13.yaml
# 用户要求恢复后，在同一 generate 命令增加 --resume。
.venv/bin/persona-loom status workspace/loom-pilot-v2-r13-benchmark --recipe tool/configs/loom-pilot-v2-r13.yaml
.venv/bin/persona-loom throughput-report workspace/loom-pilot-v2-r13-benchmark tool/configs/loom-pilot-v2-r13.yaml
```

`status` 与 `throughput-report` 只读数据库，可以在生成中运行。报告分别列出批次墙钟时间、排队时间、真实请求、后端缓存命中、实际 token 用量、提示字符变化、失败请求和保留前缀数量。历史引用调用不计入本批真实请求。不同时间段的教师延迟只能作为参考，不能据此宣称严格的因果加速倍数。

`tool/scripts/run_optimization_benchmark.py` 核验暂停快照、建立独立数据库、固定前 12 个逻辑情境、运行生成并执行实际 Factory 标签审核。包括五类任务、三种长度和 12 轮对话；失败槽位不能用后面更容易的情境替换。输出目录不可覆盖，不自动推进到 24/60/120。

R13 在 12 段实测验收后通过以下命令接续旧成果，并通过 24 和 60 段 `pilot-audit`。已有新版合格对话优先保留；同一情境不会重复计数。此处命令同样属于历史记录。

```bash
.venv/bin/persona-loom carry-optimization workspace/loom-pilot-v2-r13-benchmark \
  tool/configs/loom-pilot-v2-r11.yaml tool/configs/loom-pilot-v2-r13.yaml \
  tool/configs/isekaijoucho-pilot-teacher-r8.yaml \
  --persona-id isekaijoucho-pilot-v2-d70a058c897b
```

接续要求事实、档案、规则、情境、教师配置和评测保留项不变，并重新执行当前审核程序的所有确定性检查。教师请求必须与历史缓存完全一致，包括完整提示、消息、证据、模型参数及输出 schema；缺少相同缓存就拒绝接续，不回退到网络请求。接续后的逐轮结论还必须等于原结论。凭据明确写明 `new_teacher_judgement=false`，原始生成调用与旧审核继续可追溯，不把复用的意见称为新意见。此路径不会改变正文、标注或 SFT 监督范围。

发布会保留 `dialogue-checkpoint.jsonl`、`suffix-repair.jsonl` 和 `throughput.json`。局部重做前缀保留原始生成调用和原始尝试号，避免将一次调用登记成多个来源。运行指纹新增执行调度、提示压缩、局部修复、存储、Factory 桥和教师后端代码；改动后必须使用新配方版本。旧 `reuse-plans` 与 `carry-reviewed-data` 的边界不放宽。

## 历史修复与素材确认

R9 修复运行让生成器选择已有原文编号，由程序填入精确原文；角色侧增加此前实际表达的结构信息，并调整经历、歌词的融入方式。规则、教师和情境输入不变，复用已审核规划，重新生成对话。R8 的 11 段合格样本和失败记录独立保留；详见 `data/Isekaijoucho/pilot-v2/r9-repair-notes.md`。

2026-10-19 检查：首批规划 12/12，合格对话 11/120。流程在首批检查点退出，当前没有生成进程；原文引用及长对话重复结构问题待修复。逐项状态见 `data/Isekaijoucho/pilot-v2/implementation-status-20261019.md`。

用户已授权更换教师并指定 `gpt-6.1-sol / high`。R8 独立运行；旧教师的 9 个 R7 规划与故障记录保留。CLI 更新凭据见 `data/Isekaijoucho/pilot-v2/cli-update-r8.json`。`--target-total` 表示累计规划目标，推荐续跑时重复同一目标，避免追加多余槽位。

本阶段交付状态记录在 `data/Isekaijoucho/pilot-v2/status.json`。现有 2 段诊断数据不在本工作区，也不计入 120 段。源字幕、候选、修订转写和人工确认凭据分别保存。自动字幕不会自动成为可用于生成的证据。

**用户已于 2026-10-19 重新开机后要求恢复。** 24 段材料已确认，历史首批 12 个情境计划已通过规划审核。r3 首段 12 轮诊断因重复告别等问题被拒绝；当前使用 r8 重新规划和生成。历史 `pause-checkpoint.json` 与数据库备份保留，不再是当前执行命令。

## 源片段确认

用浏览器打开 `data/Isekaijoucho/pilot-v2/source-review-v2/review.html`。无需启动服务。

逐段播放原视频定位，确认说话人、日文原意、中文译文及前置发言。可以确认、修订或拒绝，填写简短理由。没有可确认的提问就保持缺失，不补写推测的问题。全部完成后导出 `source-clips-labels.jsonl`；未完成时可下载草稿，或依靠本机浏览器的自动保存。可导入草稿文件、已完成标签，也可粘贴 JSON/JSONL。原审核包保持不变，导出答案保存到其他位置。

2026-10-19，用户提交的审核草稿对 24 段均选择确认，并在对话中确认原文。已校验草稿与审核包哈希、登记人工确认凭据，并构建新证据版本。草稿未填写逐段理由，导入时明确记录由助手根据用户这条消息补记理由；没有修改原文或译文。凭据保存在 `data/Isekaijoucho/pilot-v2/source-confirmation-v1/`，原审核包保持不变。

24 段来自 6 个官方视频，训练 20 / 开发 4，独立来源 4 / 2，9 段带可定位的前置发言。原字幕的自动生成标记保留，人工确认是额外的可追溯记录。预检已通过，新档案 ID 为 `isekaijoucho-pilot-v2-d70a058c897b`。后续若拒绝或修订片段，应登记新版本并重新预检。

历史 R9 配方为 `tool/configs/loom-pilot-v2-r9.yaml`（ID `custom_strict_v1-pilot-v2-r9`）。最初 v2 在计划审核时暴露日期序列化问题；检查保存的候选又发现角色指令混入用户设定，因而停止 r1，收紧用户字段契约并新增独立审核后建立 r2。这些旧运行没有产生合格对话；原调用和故障记录保留，数量配方、教师和人工证据不变。

r2 的真实规划进一步暴露长证据哈希抄写错误和修复时遗漏经历数量要求。r3 给教师使用槽位内的 `F01` 等短编号，由程序恢复原始证据 ID，并在审核记录中保存对应表；修复提示保留明确数量约束。只有原始互动对齐类要求保留原场景目的，其他类别可在证据适用边界内迁移反应结构。

r4 修复了实际诊断中的提前收尾、反复晚安和资料口吻。用户模拟器有发展与收尾阶段，提前结束会记录并拒绝，不能靠继续告别凑轮数。角色回复使用真实失败回合的反馈；仅超长失败触发压缩，普通质量失败不自动越写越短。逐轮审核保留实际历史索引与拒绝原因，仍标为同源评审。

r5 在 r4 的真实预跑后增加原文对照：每轮正文风格判断绑定本人发言短编号、去标记正文的精确片段及表达比较。官方介绍和作品歌词不充当本人说话风格证据。规定组件的共同出现不单独构成模板化证据；重复措辞、重复表达动作及其对回应的影响仍须审核。歌词要求可辨认且不反转核心含义，不另加重现原曲情绪的规则。

审核漏回合、引用未来/system、声明连续却没有此前回合引用、缺少或捏造风格引用，记为 `review_protocol_failure`，属于技术失败。重试加入前次协议错误和重试编号，避免复用同一无效缓存；原候选不重生成，语义尝试不被消耗。审核真正判为不连续或风格不符时仍是质量拒绝。失败反馈同时保留确定性规则错误，避免漏昵称问题被其他逐轮意见掩盖。

## 历史版本命令与完整试样流程

R8 沿用 r7 加入的明确星期与日期的一致性校验；场景开头声称周末、工作日或具体星期时，必须与模拟日期一致。过去和未来的周末计划不会被误当作当前日期。去昵称和歌词的正文只用于人物风格观察，中文自然度与回应性检查完整原回复，避免把删除标记后留下的空缺当作模型语病。

已知质量问题单独登记，未解决的发布阻断项会阻止检查点扩量及最终发布。旧问题与新版本修正之间保存独立凭据，不覆盖历史规划。

r6 重新规划情境。公开事实数下限为 `ceil(turns / 2)`，12 轮至少 6 条；歌曲候选随轮数增加。生成器给出精确原文和具体表达动作，保存为独立的 `actor_style` 凭据，不作为评委输入或训练正文。评委的 `source_quote` 也必须逐字匹配所指原文，避免对原发言进行记忆式补写。发布保留两类凭据和审核协议失败的原始调用。

r6 改动了规划代码，不能使用仅适用于生成代码变更的 `reuse-plans`；必须重新调用规划与独立情境审核。r3→r4/r5 的历史复用仍可追溯，旧对话不会计入新版本。

以下命令在 WSL 的 `persona-loom` 仓库根目录运行。默认教师为 `tool/configs/isekaijoucho-pilot-teacher-r8.yaml`，使用 `gpt-6.1-sol / high`、Codex CLI `0.163.0`，单并发、seed 42。命令中的 `PERSONA_ID` 替换为 `source-persona` 实际返回的 ID。

```bash
# 已执行：只读导入旧资产、抓取字幕、筛选候选、生成源审核包。
.venv/bin/persona-loom import-legacy workspace/loom-pilot-v2 data/Isekaijoucho
.venv/bin/persona-loom collect-sources workspace/loom-pilot-v2 data/Isekaijoucho/pilot-v2/source-manifest.jsonl
.venv/bin/persona-loom select-source-clips workspace/loom-pilot-v2 tool/configs/isekaijoucho-v5.yaml

# 人工审核完成后执行，路径替换为实际答案文件。
.venv/bin/persona-loom import-source-review workspace/loom-pilot-v2 data/Isekaijoucho/pilot-v2/source-review-v2 /path/to/source-clips-labels.jsonl
.venv/bin/persona-loom source-persona workspace/loom-pilot-v2
.venv/bin/persona-loom pilot-preflight workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml

# 只有预检 ready=true 才会调用教师生成试样。
.venv/bin/persona-loom plan workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml --persona-id PERSONA_ID --target-total 12 --batch-size 3
.venv/bin/persona-loom generate workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml --persona-id PERSONA_ID --max-new 12 --factory-python ../llama-factory/.venv/bin/python --model ../llm-training-assets/models/Qwen3.5-4B
.venv/bin/persona-loom status workspace/loom-pilot-v2 --recipe tool/configs/loom-pilot-v2-r9.yaml

# 对 12/24/60/120 段检查点检查真实 token、所有目标标签与逻辑对话缺口。
# 每次 --output 使用新目录，审核快照不可覆盖；不传编码器时不能判定可扩量。
.venv/bin/persona-loom pilot-audit workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml --target-count 12 --factory-python ../llama-factory/.venv/bin/python --model ../llm-training-assets/models/Qwen3.5-4B --output data/Isekaijoucho/pilot-v2/audit-12-r9
```

只有生成代码改变且配方、人物、证据、歌曲、教师、规划代码和冻结评测绑定均不变时，可使用 `reuse-plans WORKSPACE SOURCE_RECIPE TARGET_RECIPE TEACHER_CONFIG --persona-id PERSONA_ID` 复用已独立审核的原情境。此命令逐条验证教师原结果、审核内容哈希和事实选择，并保存 `plan_reuse` 凭据；不复用任何旧对话或对话评审。历史 r5 已按该方式复用 r3 的 12 个情境；r6、r7 和当前 r8 均重新规划，R8 不复用旧教师审核结论。

预跑固定涵盖五类、三种长度与 12 轮对话。检查逐轮拒绝原因、真实 token、耗时和来源匹配后，再规划与生成下一批：`--limit` 对计划、`--max-new` 对生成均表示本次新增处理的槽位数。已有接受或已用完 3 次语义尝试的槽位跳过；`status` 按全工作区累计。12→24 通常新增 12 槽，24→60 新增 36 槽，60→120 新增 60 槽；有拒绝时以实际累计结果为准。

技术失败单独重试，不占语义尝试数；连续失败达到阈值停止本批。遇到质量问题修改配方、人物档案、生成/评审提示或教师配置后，必须使用新的配方 ID，不能继续往旧运行里混入。源片段确认会改变证据快照，因此全部确认后再规划。技术日志和失败记录保留在工作区。

规划阶段的容量、连接和输出格式等技术错误也会单独保存并有限重试。默认等待 15、30、60 秒；重试按本次原定目标数量扣除已完成槽位，保留既有规划，不能因重启而额外规划。持续失败时以非零状态退出并保存 `planning_interrupted`，不会更换教师。`status --recipe` 与审计报告单列规划技术失败数。

```bash
# 达到 120 个独立情境后，发布同时执行真实 Factory 标签验证。
.venv/bin/persona-loom publish workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r9 --persona-id PERSONA_ID --factory-python ../llama-factory/.venv/bin/python --model ../llm-training-assets/models/Qwen3.5-4B
.venv/bin/persona-loom calibration workspace/loom-pilot-v2 tool/configs/loom-pilot-v2-r9.yaml tool/configs/isekaijoucho-pilot-teacher-r8.yaml data/Isekaijoucho/pilot-v2/calibration-v1 --release data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r9
```

`calibration` 从不可变发布中按 8/8/12/8/4 选 40 组。同历史的另一候选最多 3 次尝试，必须先通过独立事实与规则审核。多轮抽查包含 4 段 2–6 轮、4 段 7–12 轮，均覆盖纠正、话题变化和记忆更新。HTML 不嵌入评委结论或 A/B 来源；私有映射在独立文件。所有人工标签初始为空。

试样的对照候选允许存在正文风格差异，事实、规则、记忆、历史承接、回应性和中文自然度仍是硬门槛；这些候选不进入 SFT 接受表。`private-alternatives.jsonl` 与 `private-candidate-reviews.jsonl` 保留候选及逐次审核依据，绑定文件哈希并在导入时核对。它们与评委身份、偏好结论均不嵌入匿名页面；历史校准包的导入契约继续兼容。

校准后原入口 `import-calibration` 继续可用。扩大数据集需要另行完成校准审批。上述原始试样阶段不执行 GPU 训练；后续经用户授权的 R15 小规模训练使用独立的[诊断入口](r15-pilot-diagnostic.md)，保留正式扩量和模型验收的边界。

## 版本、来源和验收

- `run_binding` 绑定配方、人物档案、证据、互动、歌曲、冻结评测保留项、教师参数哈希、生成及审核代码。运行版本与记录 ID、缓存共享边界。
- 情境先匹配原互动，再从公开事实候选中挑选适用经历。独立计划审核检查依据和同一互动的情境差异；每段互动最多支持 3 个逻辑情境。
- 用户开场必须能直接作为 user 消息；用户目标、背景与后续变化不能包含角色的歌词、昵称、特征或事实引用任务。独立审核同时检查用户/角色边界、类别适配及指定历史能力，失败时修复计划；元数据泄漏直接拒绝。
- 逐轮审核保存事实支持、回应性、记忆一致、风格、规则、自然度、使用的前文索引和解释。第二轮起必须指出此前回合。生成器自己的特征与事实标注不传给评委作质量结论。
- 长度通过本地 Factory `SupervisedDatasetProcessor` 实际编码计算。先精炼重试，再按完整回合分段，分段重新审核。发布区分 `conversations.jsonl` 的逻辑对话与 `dialogues.jsonl` 的训练片段。两个划分均必须保留 7–12 轮训练序列。
- 发布检查 100/20、五类数量、单/中/长配额、48 段新自然依据、12 段新互动对齐、来源及事件分组、逐轮审核、真实 token 和标签。部分完成留在工作区；不能冒充完整发布。
- `factory-labels.json` 保存实际编码及监督验证；正文与歌词 token 分别统计，比例偏差原样报告。
- `status --recipe` 与检查点报告包含去重教师调用数、用途及已记录耗时。引用的缓存调用保留原耗时，不把这组累计值当作本批墙钟时间；失败传输未记录的耗时不估算。
- 人工答案导入验证全部原始字段及内容哈希；缺失、重复、篡改、空判断会拒绝。相同标签重复导入不产生新的证据。原始字幕从不被修订覆盖。

## 工程验证

`tool/tests/test_loom_pilot.py` 覆盖配额、源定位、确认导入、续跑、运行版本隔离、技术/语义失败、逐轮历史引用和校准候选审核。测试中的人工凭据是临时合成夹具，不属于真实证据工作区。

`tool/scripts/create_review_fixture.py` 生成独立页面用于浏览器交互测试。`tool/scripts/verify_loom_multiturn.py` 在真实 Factory 环境检查 4/12 轮全回复监督、错误历史屏蔽、前文保留和不截断；这些工程探针不计入角色数据，也不代表模型能力。
