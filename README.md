# PersonaLoom · 织语

最新阿米娅成果：[v14训练就绪数据100／20](data/Amiya/amiya-ep08-prod-v14-r6/README.md)。包括私有训练包、审计包、对应生产源码与实际GPU预检回执；正式训练与空提示对照评测另行保存。

从所选公开渠道或本地资料建立证据数据库，再生成可追溯的角色 SFT 数据集。独立 Python 工具，采用 CLI、YAML 配置、SQLite 和原文缓存。
新入口 `persona-loom` 将证据、情境、逐轮生成、独立审核、发布和训练评测接入统一起来。训练由相邻 LLaMA-Factory 工程执行；旧 `persona-data` 入口保留兼容。

新增 [无身份提示训练方案与流程](tool/docs/no-identity-training.md)：教师生成保留完整角色资料，学生训练输入不包含角色身份指令；无情境时完全没有 system，必要记忆使用纯情境 system。首轮 300/60 数据，两路比较底座新训与 v9 续训，并以全新无身份提示会话作为主要验收条件。当前交付是管线实现与工程验证，尚未生成该批数据或训练、验收新模型。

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

需要固定角色行为时，使用[沉浸身份与每回合演唱配方](tool/configs/isekaijoucho-experience-immersive-singing.recipe.yaml)：每次正文自称ヰヰ、保持ヰ世界情緒身份，末尾演唱一行原歌词；空与短系统提示按分区固定分配，分别统计昵称、身份和演唱表现。产物为合成角色对话，先生成12条审阅，再准备正式SFT数据。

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
