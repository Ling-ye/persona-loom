# PersonaLoom · 织语

<!-- closeout-v1-status:start -->
2026-11-14：本轮已结束，**未通过验收，交付诊断模型**。两个候选均完成训练及开发检查；按训练前停止规则，两个候选均未过开发门槛时不运行新的独立终验。本轮实际使用2/2个训练候选、0/1次独立终验，没有追加训练。教师始终为gpt-6.1-sol普通模式。

模型为Qwen3.5-4B＋LoRA，交付continue-B/checkpoint-173。每条路线只评估验证损失最低的检查点，再按冻结的开发排序选择诊断模型。已暴露的开发集共32场188轮：B的新会话全名3/4、知识17/32、未知信息5/8，低于4/4、29/32、8/8门槛；长聊末尾全名4/4，姓名格式5/5，普通重复4/120，未观察到失控循环或长度截断；另有固定通用回归95/100。以上不是独立终验成绩，也不代表角色贴近程度已通过人工验收。

整合数据574段训练、136段验证；本轮新增36/9并修正1段旧训练样本，保留全部既有知识。实际训练视图2755/476个前缀，3231个真实编码前缀检查无身份system、训练与推理前缀0处差异、无截断。打包模型已真实重载，实际CLI 20轮、4次清空会话及22项回归检查通过；真实历史与输入token已核对，未隐藏注入身份。8段体验对话共24轮全部原样交付，第4段仍有两处人物知识错误。

交付：[验收报告](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-closeout-v1/report.html)、[8段原始体验对话](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-closeout-v1/experience.html)、[模型与启动说明](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-closeout-v1/README.txt)。

从persona-loom目录运行 `.venv/bin/python -B workspace/run_isekaijoucho_closeout.py status` 查看终态；`resume` 只核对已完成发布，不会追加训练。终态和审计在 `workspace/loom-no-identity-contextual-200-40-v1/closeout-20261114-v1`。本轮工程和数据已封存，既有发布目录及常用服务指针未更换。
<!-- closeout-v1-status:end -->


从所选公开渠道或本地资料建立证据数据库，再生成可追溯的角色 SFT 数据集。独立 Python 工具，采用 CLI、YAML 配置、SQLite 和原文缓存。
新入口 `persona-loom` 将证据、情境、逐轮生成、独立审核、发布和训练评测接入统一起来。训练由相邻 LLaMA-Factory 工程执行；旧 `persona-data` 入口保留兼容。

多角色与明日方舟阿米娅使用 [CharacterPack 与剧情导入流程](tool/docs/character-packs.md)：独立角色工作区、固定第8章时间边界、全部无 system 的学生样本、独立 LoRA 及 A/B/C 对照评测。新增 `prepare-character` 和 `character-experiments` 入口；首批12段需人工审阅后继续扩量。工程测试与资料导入不代表新模型已训练或通过验收。

[无身份提示训练方案与流程](tool/docs/no-identity-training.md)区分教师与学生输入。当前 `contextual_v1` 的 200/40 数据和两条训练路线已完成，取消每轮强制昵称、经历、歌词和特征配额，覆盖身份干扰、切换话题与避免重复。首版复用 `fresh-base-epoch4`，将整合数据、LoRA、现成评测和独立聊天入口交付到共享资产的 `artifacts/releases/isekaijoucho-no-identity-preview-v1`。首版进度见工作区 `loom-no-identity-contextual-200-40-v1/preview-v1/progress.json`；完整评测后置，试用版不代表目标已通过验收。后续教师保持 `gpt-6.1-sol / high` 普通模式。

<!-- balanced-recovery-v8b-status:start -->
2026-11-05：知识恢复与平衡重训已完成交付，版本为 balanced-preview-v6；完整行为验收尚未通过。418段训练、97段验证，原知识40/8已恢复，新增64/16广泛知识。训练于11月1日凌晨完成516步；按训练前规则选定epoch2/checkpoint258，再运行新52场/252轮及旧100场/840轮回归、100道通用题和20轮实际CLI。新知识11/32，新会话全名7/8，三行全名通过；1092轮原始评测未见失控循环，但普通重复和事实错误仍在。空system、无预设历史，教师gpt-6.1-sol普通模式。独立试用包、原始答案、失败说明与校验记录均已封装；既有服务指针未更换。 详见[本轮报告](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-balanced-preview-v6/REPORT.md)、[试用说明](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-balanced-preview-v6/README.md)及[数据说明](workspace/loom-no-identity-contextual-200-40-v1/knowledge-format-repair-20261031-v1/balanced-knowledge-recovery-v8b/DATASET.md)。
<!-- balanced-recovery-v8b-status:end -->

2026-10-31 追加优化已保存为[repair-preview-v5试用/诊断候选](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-repair-preview-v5/README.md)，整合数据218/57，教师仍为gpt-6.1-sol普通模式。实际20轮CLI与22/22格式回归通过，完整100场840轮无身份提示评测已完成：新会话全名20/20、长对话末尾20/20、身份干扰19/20；公开知识0/10场、仍有1次失控循环，**完整修复验收未通过**。本版排除旧知识类样本导致覆盖缩窄，后续需恢复并核对广覆盖知识、平衡重放，不能继续只补固定问法。见[完整报告与原始回答](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-repair-preview-v5/report.html)和工作区runtime-fix-latest.json。模型、数据、全部评分和失败均已保留，未切换常用服务指针。

2026-10-31 此前32/8轮次已完成生成、审核、训练与评测，教师为gpt-6.1-sol普通模式，整合数据232/48。已交付[修复试用候选及启动说明](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-repair-preview-v3/README.md)：原故障与改写53轮无循环，但309轮原始生成仍有1次知识题循环，真实CLI三行全名格式失败，**完整修复验收未通过**。全部失败保留在[报告](../llm-training-assets/artifacts/releases/isekaijoucho-no-identity-repair-preview-v3/REPORT.md)，独立100场840轮主验收尚未执行。当前状态见工作区 loom-no-identity-contextual-200-40-v1/runtime-fix-latest.json。

安装、分阶段命令、数据契约和交付边界见 [新流水线操作说明](tool/docs/loom-v1.md)。首版配方为 `custom_strict_v1`；自然版单独生成和训练。当前模型指针仍为 v9。

120 段新试样的操作见 [pilot v2](tool/docs/loom-pilot-v2.md)。[R14 完整试样](data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r14/) 已完成 100/20 划分、逐轮自动审核和真实 Factory 标签检查，包含 96 段多轮对话、541 个监督回复。24 段自然素材来自 6 个官方视频并获人工确认。用户已完成 40 组选择和 8 段抽查，又补充了“具体歌曲作品”“优美、有文学性”两项审美理由；[R15 偏好档案](data/Isekaijoucho/pilot-v2/user-style-artistic-v1/profile.json) 将它们作为独立的软定制要求。

R15 已完成 [120 段修复版发布](data/Isekaijoucho/datasets/custom-strict-v1-pilot-v2-r15-repair-v1/)：训练 100 段、开发 20 段，含 96 段多轮、541 个监督回复、421 个后续轮回复；最长 2,504 token，真实 Factory 标签检查通过、无跨划分冲突。119 段合格正文及审核原样保留，包括[原有 12 段](data/Isekaijoucho/pilot-v2/user-style-delivery-r15-v1.json)。一个耗尽槽位按用户授权修改日记字数的作用范围，在独立版本重新生成并通过审核；原版全部失败记录保留。教师为 `gpt-6.1-sol / high`、Codex CLI `0.163.0`。详见[质量报告](data/Isekaijoucho/pilot-v2/r15-repair-v1/quality-report.md)、[修复说明](tool/docs/r15-scenario-repair.md)和[交付进度](data/Isekaijoucho/pilot-v2/r15-repair-v1/progress.json)。

已新增 [R15 小规模多轮 SFT 诊断入口](tool/docs/r15-pilot-diagnostic.md)。按[最新交付要求](data/Isekaijoucho/pilot-v2/r15-completion-v1/delivery-boundary.json)，本轮 120 段数据已完成检查、保存和远端上传（[上传回执](data/Isekaijoucho/pilot-v2/r15-repair-v1/upload-receipt.json)），SFT 未启动。两组适配器训练、开发诊断和训练后的集中人工查看留待后续；原 200 个冻结情境继续保留。


源码工作区包含本仓库、LLaMA-Factory 和 `llm-training-assets/`；共享模型、产物和归档位于资产目录中。双工程目录、离线快照导出和训练桥接见 [工作区说明](tool/docs/workspace-layout.md)。

## 目录

| 目录 | 内容 |
| --- | --- |
| [`tool/`](tool/) | 源代码、渠道适配器目录、配置、测试和开发说明 |
| [`data/Isekaijoucho/`](data/Isekaijoucho/) | ヰ世界情緒资料库、原文、用户提供的歌词及当前 500 条数据集 |

数据库为 [`Isekaijoucho.sqlite`](data/Isekaijoucho/Isekaijoucho.sqlite)。本仓库保存代码和明确选定的数据快照；日常采集与生成写入 Git 忽略的 `workspace/`。

## 安装工具

Python 3.11+，推荐 WSL/Linux。在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e './tool[test]'
persona-data channels list
```

完整命令与配置见 [工具说明](tool/README.md)，适配器契约见 [适配器开发说明](tool/docs/adapters.md)。生成依赖自行登录、可用的 Codex CLI；采集和读取数据库不要求生成后端。CLI 路径和模型名按本机账号配置；tokenizer 与训练框架检查是可选项。

## 通用流程

```bash
cd tool
persona-data collect --config configs/person-demo.yaml --no-search
persona-data build --config configs/person-demo.yaml --recipe configs/public-style.recipe.yaml --target 12
persona-data validate BUILD_ID --config configs/person-demo.yaml
```

`person-demo` 是原创虚构人物示例，`BUILD_ID` 使用构建返回值。
人物、输出语言和渠道独立配置；配方控制主题、轮数及可选唱词。
原始资料 → 带上下文的证据 → 有来源支持的风格画像 → 自动生成与审核 → 统一导出。
输出包括 train/validation/test、来源追溯、自动检查结果、覆盖报告和缺口。

数据库记录持久的来源组归属，新增资料不会打乱旧划分；证据和画像版本不会覆盖旧记录。
继续ヰ世界情緒实例请使用 [通用配置](tool/configs/isekaijoucho-general.yaml)，
按 [工具说明](tool/README.md) 先恢复到新的运行时目录。

## 公开经历与角色表达

新增[经历对话配方](tool/configs/isekaijoucho-experience.recipe.yaml)，结合 [Character-LLM](https://github.com/choosewhatulike/trainable-agents) 的经历重建思路和 [RoleLLM](https://github.com/InteractiveNLP-Team/RoleLLM-public) 的知识、表达分工：公开演出、创作、合作先形成有原文依据的经历卡，再进入自然的 2–4 轮聊天。部分日常对话保留为普通交流，避免每次回复都报履历。

事实和表达由两次独立审核分别检查，任一失败即拒收；表达审核检查去掉昵称、唱词后的正文，百科腔和装饰口癖不能代替角色风格。导出保存逐轮证据与两项分数，`evaluate-role` 可对训练后模型的实际回答进行同样的分项审核。使用方式、数据分区与限制见[重构说明](tool/docs/experience-role-refactor.md)。旧配方和下述已发布数据继续保留。

历史[沉浸身份与每回合演唱配方](tool/configs/isekaijoucho-experience-immersive-singing.recipe.yaml)曾要求每次自称ヰヰ、末尾演唱原歌词，并混合空与短system。当前无需身份提示方案使用contextual_v1，取消这些逐轮硬要求；该历史配方仅供复查。

## 历史数据发布（500 条）

更新日期：2026-10-07，最新构建 `f24fcb33ecf7896c4982bac4`。

[该历史数据集](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/)为 500 条角色与文字唱歌对话：
训练 400、验证 50、测试 50，共 997 次 assistant 回复。
原 200 条完整继承；新增 300 条的每个回复至少体现两种角色特征，其中一处有明确辨识度，允许高频、鲜明地放大本人公开表达。
每回合正文以“ヰヰ”自称、呈现有公开依据的角色特征，结尾附 `♪` 与一行真实日语歌词；三项覆盖率均为 100%。

- [数据库与发布摘要](data/Isekaijoucho/README.md)：138 份文档、247 个版本、503 条历史及当前证据。
- [全部对话审阅页](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/review.html)、[6 条实际测试样例](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/test_examples.md)。
- [逐首覆盖、特征频次与唱词复用](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/behavior_report.json)、[来源和逐回合审核](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/provenance.json)。
- [数据检查](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/validation.json)、[LLaMA-Factory 加载检查](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/llamafactory_validation.json)：实际 tokenizer 最大 1046 tokens，低于 2048 上限。
- [训练后评测提示](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/evaluation_prompts.jsonl)、[建议推理 system](data/Isekaijoucho/exports/f24fcb33ecf7896c4982bac4/inference_system.txt)。
- [38 首完整歌词](data/Isekaijoucho/songs/catalog.json)及原件继续保留，全部曲目已有唱词进入训练文本。
- 历史 [原200条角色唱歌数据](data/Isekaijoucho/exports/143bfe8953a06f927a882fbf/)、[普通风格数据](data/Isekaijoucho/exports/5912ce003ed30d42b8056f1c/) 和 [200 条唱词数据](data/Isekaijoucho/reviews/93162d94e197506450e99a19/) 保持原样。

本实例使用 [专用配方](tool/configs/isekaijoucho-persona-strong-expansion.recipe.yaml)；通用配方保持默认可选行为。
昵称是用户指定的角色规则；特征池只来自训练分区的本人原话。歌词明确共享，事实和风格证据保持原有分区约束。
验证、测试使用训练出现过的唱词和接唱组合，评估新的对话情境；不能用于声称未见歌曲泛化或完整歌词记忆。

该历史发布没有待补样本，`human_verified` 为 false；机器审核不能证明合成内容由本人说过。
本次已完成数据库与文本数据集更新，尚未训练模型权重；实际行为保持率须在训练后另测。

## 恢复数据库

可以直接用 SQLite 以只读方式查看 `data/Isekaijoucho/Isekaijoucho.sqlite`。需要通过 CLI 继续处理时，先恢复到工作目录：

```bash
python tool/scripts/restore_snapshot.py --destination tool/workspace/isekaijoucho-general
persona-data status --workspace tool/workspace/isekaijoucho-general
```

脚本会校验快照哈希和数据库完整性，将数据库恢复为运行时文件名 `corpus.sqlite`，并复制关联原文及资产。目标目录必须不存在或为空；已提交的 `Isekaijoucho.sqlite` 不会被修改。恢复后可使用 `tool/configs/isekaijoucho-general.yaml`，生成前需设置本账号可用的 CLI 与模型。

## 当前边界

默认 build/run 已使用人物无关的配方流程，覆盖中文、日文、英文的离线测试；
新通用流程已通过 GPT-6.1-Sol 真实生成与审核产出上述生产数据。部分历史试样脚本仍针对该角色和固定的 100/200 条配方。公开网页、Wiki、字幕和本地导入已有实际成功记录；RSS 尚未完成真实渠道验证，X 公开适配器未取得成功帖文。X API、Bilibili、微博仍为计划项。

现有唱词样本保留在 `reviews/<build_id>/dataset/`。通用 `export` 现可兼容旧唱词构建并保持消息内容，
导出后可统一 `validate`。发布新数据用 `snapshot` 写入新目录，歌曲目录和正文由数据库派生。
历史构建保留在数据库，不等于当前训练集；机器审核不等于人工确认。

## 许可与数据来源

本仓库原有 [MIT 许可证](LICENSE)适用于工具代码及项目自有说明。`data/` 下采集原文、歌词和包含第三方内容的衍生样本不因此获得 MIT 授权，其权利与使用条件以原始来源为准；详见[数据说明](data/Isekaijoucho/README.md)。本项目与角色本人及所属机构无隶属关系。


<!-- relation-repair-v9-status:start -->
本轮 `relation-restraint-repeat-20261105-v9` 已完成数据、训练、实际加载和全部评测，发布独立诊断试用包 `isekaijoucho-no-identity-relations-preview-v7`。新增 120/30 段由 gpt-6.1-sol 普通模式生成、审核并逐段复核，整合为 538/127；旧知识样本保留。290 步训练完成，仅旧 32 场/188 轮开发集参与选模，按预先固定的知识优先规则选择 checkpoint-145。

新 48 场/196 轮同题对照：知识 12/32 → 13/32，未知信息前两轮 8/16 → 13/16，普通及长聊无必要重复 0/110 → 3/110；新会话全名 6/6、长聊末轮全名 8/8、多行全名 3/3，通用题双方 96/100。旧 100 场/840 轮教师回归：身份干扰保持 20/20，失控循环与长度截停均为 0，普通重复 58 轮（仅教师统计，未逐项主代理裁定）。知识组 14/30，包含一轮普通盆栽题；严格对照以新题为准。

实际 CLI 20 轮通过，1916 轮实际输入及 2759 个训练前缀通过空 system、真实 user/assistant 历史的审计。**本轮未通过完整验收，暂不建议替换 v6**：人物关系仍错配，未知仍偶发无据否定，普通重复退步。旧模型和生产指针保留。完整报告、原文、评分修正和试用命令见 [本地报告](http://127.0.0.1:8776/report.html)；关机后报告文件仍保存在发布目录的 `report.html` 与 `README.md`。本轮新题现已曝光，后续只作回归，不能再次宣称独立验收。
<!-- relation-repair-v9-status:end -->
