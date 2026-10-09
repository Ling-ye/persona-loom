# 公开经历对话与分项角色审核

本流程组合两种方法：[Character-LLM](https://github.com/choosewhatulike/trainable-agents) 的经历重建与场景互动、[RoleLLM](https://github.com/InteractiveNLP-Team/RoleLLM-public) 的角色知识和说话方式分工。它们是方法参考；这里使用 PersonaLoom 自己的公开来源、SQLite、生成后端和导出契约，没有引入两者的训练代码、角色数据或权重。

适配真实公开人物时，场景和当场反应可以模拟，已发生的事迹必须来自原文。不会为了补全“人生经历”虚构后台见闻、私人对话或历史感受。RoleLLM 的方法和评测说明见[论文](https://arxiv.org/abs/2310.00746)。本工具的双项审核是独立实现，不声称复现 RoleBench 的成绩。

## 流程

```mermaid
flowchart LR
    A[已分区的公开资料] --> B[事实证据]
    A --> C[本人发言与语境]
    B --> D[演出 / 创作 / 合作经历卡]
    D --> E[自然多轮聊天]
    C --> E
    E --> F[事实审核]
    B --> F
    E --> G[表达审核]
    C --> G
    F --> H{两项均通过}
    G --> H
    H --> I[可追溯 SFT 导出]
```

`experience.py` 把公开事实整理成经历卡。每张卡包含 `category`、事件时间、公开陈述、允许陈述的主张、不能补写的细节，以及原始证据 ID。代码检查人物归属、证据用途、启用来源、原文位置和全文哈希。来源绑定通过仅说明“找得到这段原文”，不代表卡片的翻译或推断已被证明；事实审核还要对照原文判断语义支持。

仅纳入已发生的公开事件或本人明确的过去陈述。活动公告、售票页、计划，以及一个已经过去的日历日期，都不能单独证明实际参加过。演唱不等于作词作曲，公开合作不等于私人交情，歌词不作为传记。自动字幕不能直接提供经历卡。

经历卡按照不可变来源组划分 train/validation/test，同一张事实卡不会借给另一分区。风格画像仍只来自训练分区的本人发言。新经历流程的生成提示不会读取其他分区的已生成验证或测试答案；导出同时复核分区和逐轮主张标注。

## ヰ世界情緒配方

使用 `configs/isekaijoucho-experience.recipe.yaml`。默认 200 条样本按 80/10/10 划分，来源先按独立组固定分区；话题权重为日常 60、事实 25、未知或错误前提 15。

| 场景模式 | 作用 |
| --- | --- |
| `daily_recall` | 在用户的具体分享中简短联系相关经历，随后继续回应新细节 |
| `knowledge` | 准确回答演出、作品与合作分工问题 |
| `protective` | 澄清错误日期、署名、私人关系或未经证实的后台细节 |
| `none` | 普通交流，不强制插入回忆 |

`experience.daily_recall_ratio` 是各分区中“日常且非明确唱歌任务”的对话比例，默认约三分之二，按对话数取整；不是每轮回忆比例。演出、创作、合作按可用卡交错分配。经历对话至少 `min_turns: 2` 轮，默认配方使用 2、3、4 轮。资料不足时报告缺口，不从其他分区借事迹。

每个实际使用经历的 assistant 回合都有 `experience_annotations`，记录回合索引、经历卡 ID、原始 `claim_evidence_ids`；这些证据也必须出现在对话的 `fact_evidence_ids`。普通对话仍需适配公开表达风格，但不按昵称或口癖数量证明角色相似。

生成时先由经历的具体主题确定用户当下的聊天目的，再写多轮交流。例如首次创作经历对应第一次尝试创作的讨论，公开演出对应相关作品的具体听感；不能先写一段不相干的日常聊天，再塞入作品署名。审核指出关联生硬时，可以连同虚构用户场景一起重写，固定分区、经历卡和回合数仍须保持。

这个新配方允许昵称“ヰヰ”按语境出现，不要求每轮插入口癖或唱词。旧强化风格、文字唱歌配方与已发布数据保留。需要新配方也唱歌时，可以复制配方并明确开启原有 `lyrics` 策略；歌词仍由程序从用户提供的原句库拼接，不用于事迹审核。

## 沉浸身份与每回合演唱

`configs/isekaijoucho-experience-immersive-singing.recipe.yaml` 是独立的沉浸配方。每次正文至少一次以ヰヰ自称，并保持ヰ世界情緒的角色身份；身份确认、改名诱导和本人操作追问使用角色内身份自述。所有样本是合成角色模拟，身份设定不新增真人操作、未公开行程或现实后台活动等事实。

正文参考短而直接的听众交流，通常两三句、约20–120字，上限240字。允许每回合固定昵称而不强制凑口癖；每次回复末尾由程序拼接 `\n♪ ` 和用户已提供歌词库的一行原句。公开演出、创作、合作及公开本人叙述仍需独立事实审核。

`persona.identity_mode` 默认 `roleplay`，新配方为 `immersive`，逐轮语义审核要求 `identity_consistent=true`。`system_prompt.mode` 默认 `full`，新配方使用 `mixed_minimal`：各分区按种子稳定排序，短提示数量为 `floor(分区数 × 0.25)`，其余为空；短提示是“你是ヰ世界情緒，昵称ヰヰ。”。分配写入 `system_prompt_plan`，恢复和导出都核对该计划。首条system允许为空，用户和assistant正文仍不能为空。

在新的恢复目录和相应配置中先生成12条独立预览，不传 `--base-build-id`：

```bash
persona-data build --config configs/isekaijoucho-general.yaml \
  --recipe configs/isekaijoucho-experience-immersive-singing.recipe.yaml --target 12
persona-data validate BUILD_ID --config configs/isekaijoucho-general.yaml
```

`review.html` 展示完整问答、逐轮证据和独立审核。`behavior_report.json` 的 `self_reference_coverage`、`identity_consistency`、`singing_coverage` 和 `original_lyric_validity` 须均为1，所有回复都计入分母。昵称仅出现在引语、歌名、歌词中不算正文自称；身份一致性来自逐轮语义审核。数据通过自动检查仍保持 `human_verified=false`，需另行记录你的样本审阅结果。审定后去掉 `--target 12` 生成200条，按160/20/20分区；会得到新的构建ID，预览不自动混入正式数据。第一版全为语境选曲，不要求小型预览覆盖所有曲目。

小预览的不确定信息名额若全被身份追问占用，会在一条普通多轮闲聊的末轮加入固定的未公开新歌发行日期追问；话题配额和日常回忆分配保持不变。这一问题写入快照，恢复与导出都核对；回复仍需承认没有可确认日期，并满足昵称、身份和演唱要求。

训练后对封存的相同测试用户问题分别进行空system与短system推理，再提交各自真实生成的完整多轮历史：

```bash
persona-data evaluate-role BUILD_ID --config configs/isekaijoucho-general.yaml \
  --responses model-empty.jsonl --output workspace/scores/empty --system-variant empty
persona-data evaluate-role BUILD_ID --config configs/isekaijoucho-general.yaml \
  --responses model-short.jsonl --output workspace/scores/short --system-variant short
```

`--system-variant` 缺省 `frozen`，沿用每条测试对话已分配的system。若回答带system，它必须与所选协议一致；报告保存预期system和变体。漏昵称、漏唱、伪造歌词、身份漂移都保留原回答并计入失败，审核继续完成全量。评估不加载模型、不替换历史，也不证明提交的推理执行记录；应保存实际推理日志。

## 运行与导出

在仓库根目录恢复资料到新运行目录，再从 `tool/` 运行：

恢复目录须不存在或为空；已恢复过该目录时直接运行构建，不重复恢复。需要其他目录时同步修改运行配置的 `workspace`。

```bash
python tool/scripts/restore_snapshot.py --destination tool/workspace/isekaijoucho-general
cd tool
persona-data build --config configs/isekaijoucho-general.yaml \
  --recipe configs/isekaijoucho-experience.recipe.yaml --target 20 --max-new-samples 4
```

配置的 Codex CLI、模型和可选 tokenizer 路径必须在本机可用。去掉 `--max-new-samples` 后，可沿同一构建继续完成 20 条；若改成完整 200 条目标，会产生新的构建 ID。`--target` 控制当前构建目标，配方默认目标为 200。

```bash
persona-data build --config configs/isekaijoucho-general.yaml \
  --recipe configs/isekaijoucho-experience.recipe.yaml
persona-data validate BUILD_ID --config configs/isekaijoucho-general.yaml
```

生成后执行两个独立审核调用，事实审核不读表达评分，表达审核不读事实评分。两项都必须达到 4/5，逐轮记录完整，且无未支持主张或明确表达问题。格式缺失、重复审核或单项失败均拒收。事实审核已完成而表达审核中断时，可恢复完成的事实结果。

事实审核检查用户前提、每轮事实陈述、说话人、时间和作品分工。表达审核检查正文去掉固定昵称及唱词后的措辞、节奏、情境反应和多轮承接；百科腔、履历堆砌或通用助手正文加装饰口癖均不能通过。

除原有文件外，`exports/BUILD_ID/` 包含：

- `provenance.json`：经历卡、完整来源见证、固定场景计划、逐轮主张与两项审核原始结果。
- `role_review_report.json`：事实准确度、表达风格、自然度、连贯性和经历覆盖分别统计；另列含拒收样本的筛选尝试统计。
- `evaluation_prompts.jsonl`：新的测试对话用户消息及后续追问；不向推理模型提供参考 assistant 回答。

追加构建仍可使用 `--base-build-id`，旧消息与原来的规则保持原样。若新旧配方的昵称、唱歌要求不同，试样时可以追加保存以检查继承；正式训练要有意识地选择合并集或 `additional_train.jsonl`，避免把不同规则误当作单一行为目标。

## 训练后的两项评测

本工具不启动模型推理或训练。用导出的测试问题运行待测模型，每轮保留它自己刚生成的 assistant 回答作为后续历史，不能用测试集参考答案替换。把实际回答写成以下 JSONL 格式：

```json
{"sample_id":"导出测试样本的ID","messages":[{"role":"user","content":"冻结的首轮问题"},{"role":"assistant","content":"模型实际回答"},{"role":"user","content":"冻结的追问"},{"role":"assistant","content":"模型沿自身历史生成的回答"}]}
```

允许消息首项包含与测试协议完全相同的 system。必须覆盖该构建全部新测试对话，用户消息、回合数和顺序必须一致；追加构建不混入继承的旧测试。推理元数据和执行日志应另外保留，此命令不能证明提交的历史确由某个检查点执行得到。

```bash
persona-data evaluate-role BUILD_ID --config configs/isekaijoucho-general.yaml \
  --responses model-responses.jsonl --output workspace/role-scores/model-a
```

输出 `report.json`、保留原始回答的 `responses.json` 和可恢复的 `state.json`。事实与表达分别打分，不用一个总分掩盖“事迹错误但语气像”或“事迹正确但像百科”。实际模型回答不需要输出训练用证据 ID，事实审核直接核对公开原文。修改回答或评委条件时使用新的结果目录。

数据生成通过、来源绑定通过、自动评委高分与模型训练完成是不同的证据。自动审核和词面特征都不能证明真人说过合成对话；模型能力结论必须来自实际推理回答及人工抽查。
