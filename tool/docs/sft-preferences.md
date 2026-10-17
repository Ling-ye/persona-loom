# SFT 与偏好数据

本流程在同一证据库上准备针对性 SFT，再接收选定 SFT 模型的真实回答构建 DPO 偏好对。PersonaLoom 不启动 GPU 训练；模型推理、优化器和检查点由训练项目管理。

## 监督边界

`curriculum` 保持旧配方默认行为，支持1–8轮对话。可选 `sources.response_cases` 指向带模型、参数和原始文件哈希的真实失败记录。修复组使用 `response_case_ids`，每个案例只生成一条新回答，历史原样保留，用户问题不能改写。记录中 `supervision` 为 `last_assistant`；普通对话为 `all_assistant`。

通用 `messages` 不能表达逐条 loss mask。混合训练集的 `train.jsonl` 用于交换和审阅，不能直接按普通 Factory 数据加载。先在已有训练环境运行：

```bash
persona-data prepare-factory --records RELEASE/records.jsonl \
  --model /path/to/Qwen3.5-4B --output /path/to/new-tokenized --cutoff-len 2048
```

此入口延迟导入 LLaMA-Factory，通过实际 `qwen3_5` 编码器生成 `input_ids/labels`，逐段验证用户/system不受监督、旧错误历史被屏蔽、全部目标回答完整。超长就报错，不截断。训练配置必须绑定生成的数据哈希并使用 `tokenized_path`。检查输出中的训练数量，不能根据原始文件行数推测 optimizer steps。

## 歌词与来源

`lyric_recognition: recognizable` 可选，默认仍为 `exact`。原文与 `lyric_text` 分开，改写记录需要独立审核接受、原文与改写哈希以及具体理由。歌曲标题、唱歌符号或泛化主题相似不足以通过。歌词不是人物经历的证据。训练可以选少量重点句，评测使用完整歌曲库；不把重点句当推理白名单。

每个受监督回答的经历主张关联正文位置、经历卡、原文版本及字符位置。已有 `experience.require_each_reply` 和人物策略继续可选，不把某个角色要求写进通用默认行为。

审核可引用已提供的经历卡ID或其真实原文片段ID；片段ID只解析到此次可见的对应经历卡，未知ID仍拒绝。偏好记录分别保存`raw_review`与解析后的`review`。歌词引用若分散在回答中，各片段必须按顺序逐字存在；不会通过模糊改词来修复引用，也不会改动审核结论。

`generation.allow_same_experience_deepening: true` 允许多轮围绕同一经历回应新的用户细节、限制或纠正，不要求每轮换事件或再报一次完整作品名；机械复述、忽略用户变化及无据新增历史细节仍拒绝。默认关闭，保持旧配方行为。旧构建切换这一个规则时，可用 `curriculum-migrate-deepening --source OLD --recipe NEW.yaml --output NEW` 创建独立构建：只接受这一项配方差异，保留旧合格样本和原评审政策、全部拒绝与尝试记录，剩余槽位使用有限的新政策重试。旧拒绝不会直接改成合格；新旧构建分别保留哈希和数据库。

## 偏好数据接口

输入为 JSONL，每行包含 `pair_id`、`split`（train/validation）、`category`、共享 `prompt` 消息、`evidence_ids`、两个 `candidates`。每个候选保存 `response`、`prompt_sha256`、`model_sha256` 和 `generation`。`parent_hash` 必须是已选 SFT adapter 的实际哈希。

允许一个候选标为 `teacher_repair`，但必须保留教师模型、请求哈希、被修复回答哈希及其策略权重哈希；不能冒充模型自己生成的答案。两个分支始终使用相同 system、问题和历史。历史测试一旦用于修复或偏好训练，就从之后的独立评测中退役。

```bash
persona-data preferences build --input policy-candidates.jsonl \
  --recipe curriculum.yaml --output new-preferences --parent-hash SHA256
persona-data preferences validate new-preferences
persona-data preferences export new-preferences
```

构建器独立审核任务完成、事实支持、角色自称和歌词来源。人物感不能抵消错误事实；无法确定谁更好或双方不合格的对话不强行选赢家。超过2:1字符长度差的配对拒绝入库。导出 TRL 的 `prompt/chosen/rejected`，以及 Factory 的 ShareGPT ranking 文件与 `dataset_info.json`，同时保存原始候选、证据、自动审核和拒绝原因。导出完成不表示训练就绪，仍需要配额、token长度和参考策略检查。

两边都具备正文自称和可辨认歌词的配对标为优先难例；被拒绝一方的自称与唱词也需单独给出原回答引用和歌词来源ID。不能只搜索昵称或音符号就认定两边形式均合格。旧记录缺少这项审核时仍可读取，但不自动获得难例标记。

事实问题必须明确归属：`unsupported_claims`仅记录chosen的无据主张，非空就拒绝；`rejected_unsupported_claims`记录被拒绝回答的问题。旧版评审若误把明确以“回答0/回答1”开头的被拒绝方问题放入通用字段，可执行本地版本化复核：

```bash
persona-data preferences revalidate old-preferences --input original-candidates.jsonl \
  --output preferences-scope-v2
```

此命令不调用模型。只处理明确指向被拒绝编号、且错误引用仅存在于该方回答的旧记录；归属模糊、涉及双方或chosen的问题仍拒绝。原始输入、来源、审核和构建文件逐字复制到`legacy/`，字段归属变化记入`scope-audit.json`，`raw_review`保持原样。旧构建须完整结束，输入与原哈希相符，新输出必须独立。已有新结构不会被重新解释；原来源绑定、任务、歌词和错误类别检查全部保留。

同一用户场景下不同的真实错误历史可以作为同组训练修复变体，单独记录而不冒充全新场景；完全重复的历史仍拒绝，相关场景绝不能跨集合。

偏好构建与导出也执行这一隔离检查：更换system不能掩盖重复对话，修改模型历史不能让同一用户场景跨入开发集。完整用户语境的近重复和具体的相同开场都会被检查。同集合中的历史或追问变体单独记录在`overlap-audit.json`；来源样本ID、记录哈希及真实历史来源保存在`prompt_provenance`，旧数据缺少这些可选字段时仍可读取。

冻结失败案例不能为场景多样性改写原问题。此类样本按完整历史和当前问题去重，场景摘要相似本身不构成拒绝理由；事实、表达与来源审核保持。已有构建遇到旧版场景去重误拒时，可在旧进程退出且使用原版本 `curriculum --plan-only` 导出完整快照后，以 `curriculum-migrate-repair-context --source OLD --recipe SAME.yaml --output NEW` 创建一次性迁移。配方、来源和配额必须完全相同；旧合格样本和拒绝记录原样保留，剩余槽位按新规则重新生成和审核，不直接翻转旧判定。

## 本轮实验复现

`scripts/prepare_isekaijoucho_v10.py` 从既有 v9 实验核验80条回放、选取80条真实失败案例并冻结输入。生成320条新训练对话和40条开发对话，与回放合成400条训练数据。20条试批占用正式配额。新留出问题由 `scenario_sets.freeze` 在训练材料固定后独立生成，在任何新模型推理前冻结。

`dataset_release.finalize` 重新核对审核记录、正文引用、原文哈希、300/100 system分配及场景重复；有缺口就拒绝发布完整版本。运行缓存留在忽略的 workspace；选定的发布数据放入版本化数据目录，旧数据库和数据版本保留。

事实迁移测试可向 `scenario_sets.freeze` 传入已审核的 `training_records`。构建器只从训练集的受监督正文提取事实锚点，忽略开发数据与被屏蔽的错误历史；事实题绑定具体样本、回合和正文哈希。独立审核要求整道题能由所绑定的训练事实和原文完成，避免因为共享一张证据卡，就误称邻接文档里的未教细节也已学过。未提供训练材料时，默认仅标记“证据可用、训练暴露未确认”。现有闲聊问题可作为显式的 `seed_scenarios` 复用，重新检查来源、格式和重合，不能以此绕过事实题的独立审核。

如果全部普通重试已用完但仍有缺口，可以复制同一配方，仅将 `generation.retry_budget_epoch` 从0改为1，再创建独立修复构建：

```bash
persona-data curriculum-recover --source workspace/original-build \
  --recipe curriculum-retry.yaml --output workspace/recovery-build
persona-data curriculum --recipe curriculum-retry.yaml --output workspace/recovery-build
```

恢复入口核对构建代码、来源、场景配额和审核规则相同，原样保留合格样本、缓存与失败历史，并记录原构建哈希。不会放宽门槛、无限重试或覆盖旧结果。原构建仍在运行、尚有普通重试，或源文件发生变化时拒绝恢复。

参考方法：[RoleLLM](https://github.com/InteractiveNLP-Team/RoleLLM-public)、[Character-LLM](https://github.com/choosewhatulike/trainable-agents)、[Tülu 3](https://allenai.org/blog/tulu-3-technical)。这些方法没有证明本项目的配额或参数最优，改善需要同条件的新测试验证。
