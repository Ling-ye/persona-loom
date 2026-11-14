# 多角色与阿米娅（第8章结束）

这个入口在 PersonaLoom 的现有 plan → generate → publish 上增加版本化角色包和剧情证据，不改变旧角色对象缺省字段的序列化。角色、证据、教师缓存、运行指纹和适配器分别存放。新增角色先创建独立工作区。

## 已实现的范围

- CharacterPack 绑定名字/别名、世界、截止点、默认对话对象、表达边界、BehaviorPack、PersonaSpec、场景池和评测主题。
- prepare-character 支持固定 commit 的明日方舟原始脚本、PRTS /w/ 网页、MediaWiki 正文和本地 UTF-8 文本。原始响应与抽取正文分别保存 SHA256；Wiki 修订号可指定并核验。
- 剧情保留说话人、原始行号、字符跨度、Decision / Predicate 和独立分支路径。旁白、其他角色的台词留在 parsed/，不自动变为目标角色的表达证据。
- 本人台词自动导入的用途只有 expression / reaction。fact / experience 必须由配置中的 selections 明确选择原文、说明知情依据、获知章节和事件时间。推测、未知、未来或缺少时间信息的条目进入 needs_review。
- 本版所有学生样本均为 user / assistant。身份提示、证据编号、角色卡和审核说明仅供教师；过长样本精炼后重新审核，仍超长则拒绝，不通过补 system 记忆绕过。
- character-experiments 导出干净 Qwen3.5-4B 上的新 LoRA，以及 A（底座空提示）、B（底座角色卡）、C（新适配器空提示）三组配置。
- character-score / character-compare 检查真实模型输出的会话、系统提示、编码回执和模型绑定。盲评支持去掉姓名与称呼；缺少实际输出或人工标签时不会标为验收通过。

源码依据：ASTR-Script 的字符串解析和选项链接算法来自固定版本
[76ad08a1](https://github.com/050644zf/ASTR-Script/tree/76ad08a1fd814e06980bdb43e19b59393553ce43)，
修改说明在 vendor/astr.py，MIT 许可证随包分发。没有引入其 Git、文件搬运或资源下载脚本。

## 首版资料与限制

[角色与资料清单](../configs/amiya-ep08.character.yaml)固定 ArknightsGameData commit
bee3f83c5d60590b5e1cd42b8d09d00ce32ab10d，列出183份主线0–8章脚本，其中
level_spst_08-01 至 level_spst_08-05 是隐藏剧情。清单中 published_at 是采集的**源版本发布日期**，
不是剧情发生日期，也不是该剧情首次上线日期；事件与获知时间单独保存在 canon。

PRTS 角色页作为档案/中文语音定位来源；0-1 END 与游戏原文交叉核对并去重。当前角色页包含后续新增内容，
不会因为页面中出现某条文字就将其加入第8章角色记忆。萌娘百科访问失败会在 coverage.json 中报告，
可以通过本地文本与明确的 selections 补入可确认的材料。

当前配置只有9条显式选择、已核对原文定位的种子事实，目的是先验证导入和12段试样流程；
其余本人台词不自动升级为完整世界知识。这不是完整的第8章阿米娅知识库。
扩展事实、语音或档案时，需要核实来源年代与知情依据，更新角色版本并建立新工作区。
同一发言中的愿望、假设、他人经历和转述须保持原有性质。

分支解析失败、未知说话人或路径数量超出128上限的场景被隔离，不能展平使用。
coverage.json 提供逐来源状态与错误，parsed/ 保留成功路径及原始控制行。
“资料已下载”“表达可用”“事实可用”和“模型通过验收”是不同状态。

## 人物感修订与同开场对照

[语气配置](../configs/amiya-ep08.voice-v3.character.yaml)新增可选的 `voice_facets`。
每项包含适用情境、表达解释、反例、适用限制，以及至少两条精确的来源/行号/原话。
准备阶段只允许角色本人、时间有效、属于 train 的表达证据；错误归属、验证原文、未来信息均拒绝。
初版有6项参考、18处台词，覆盖保护人的立场、带有疑虑的责任感、与博士互相信任、
日常轻松、行动担当和不总是圆熟的表达。最新 voice-v5 配置扩展为8项、24处台词，
增加接近陌生人与留意日常美好；这些是有依据的编辑解释，不是新增剧情事实。

生成器和独立审核共享这些表达证据，事实断言仍受原来的 fact 证据约束。
审核新增整段 `voice_assessment`：`generic`（通用助理）、`caricature`（口癖/夸张模仿）、
`supported`（能定位具体表达依据）、`neutral_task`（纯功能任务没有充分人格辨识机会）。
前两者拒绝；`supported` 必须精确指出去掉姓名/称呼后的回复片段和对应特征证据，不能只说“都很温柔”。
`neutral_task` 仅允许 general 类，不能被解释为人物相似度通过。
整段风格失败会进入重写反馈；多轮重写只传失败类别，不能泄漏被放弃的后续用户发言。

最初的有界风格校准使用以下版本（保留历史命令，不覆盖原输出）：

~~~bash
persona-loom prepare-character workspace/amiya-ep08-voice-v3 \
  tool/configs/amiya-ep08.voice-v3.character.yaml \
  --evaluation-output workspace/amiya-ep08-voice-v3/evaluation \
  --evaluation-probes tool/configs/amiya-ep08.evaluation.yaml

persona-loom character-voice-preview workspace/amiya-ep08-voice-v3 amiya-ep08-voice-v3 \
  tool/configs/amiya-ep08.teacher.yaml workspace/amiya-samples-v2 workspace/amiya-voice-v4 \
  --limit 12 --concurrency 3 --probes tool/configs/amiya-voice-probes-v1.yaml
~~~

页面保留12组完全相同用户开场的旧/新单轮对照，并补2段3轮短对话。
A明确标为旧版、B为新版。配置逐轮必含词时默认展示完整回复，另可展开去掉姓名和称呼的版本；没有该要求时仍默认去标记。这不是盲评实验。
不拼接依赖旧回复的后续用户发言。每个单轮最多3次尝试，失败记录保存在工作区和 `assessments.jsonl`，
多轮探针保留首次实际生成结果。自动审核失败的最终候选也保留供诊断，不伪装成合格样本。
`records.jsonl` 是教师示范，`training_accepted` 始终为 false；这个页面的判断不能解锁扩量或训练。
旧样本、旧评测题和旧缓存不变；新工作区先冻结新的评测绑定。
首批事实仍只有9条（train为4条），本轮针对表达，不表示已经补齐角色的世界知识。

## 根据编辑判断定向优化（voice-v5）

用户委托的编辑审阅将 v4 分为6组风格保留、7组重写、1组纯功能任务。
本轮采用 [voice-v4 角色配置](../configs/amiya-ep08.voice-v4.character.yaml)，
生产配方预留 [voice-v5](../configs/amiya-ep08.voice-v5.recipe.yaml)。
审核重点是具体情境、关系、反应选择和措辞的组合：不把自报感染者身份、称呼、
泛泛的担心或“我来承担”单独当作人物感。关心博士仍可有不同意见；主动承担须保留未知条件。
日常可以有认真却不完全熟练的接话，随后安静相处不必逐轮加戏。

~~~bash
persona-loom prepare-character workspace/amiya-ep08-voice-v4 \
  tool/configs/amiya-ep08.voice-v4.character.yaml \
  --evaluation-output workspace/amiya-ep08-voice-v4/evaluation/heldout \
  --evaluation-probes tool/configs/amiya-ep08.evaluation.yaml

persona-loom character-refine-preview workspace/amiya-ep08-voice-v4 amiya-ep08-voice-v4 \
  tool/configs/amiya-ep08.teacher.yaml workspace/amiya-voice-v4 \
  workspace/amiya-voice-v4-style-review-v1 tool/configs/amiya-ep08.voice-v5.refinement.yaml \
  workspace/amiya-voice-v5 --source-workspace workspace/amiya-ep08-voice-v3 --concurrency 3
~~~

`character-refine-preview` 校验旧包、编辑判断和每条记录的哈希，要求修改说明恰好覆盖待重写项。
保留项维持原始记录、原角色版本及内容哈希，不标成新版生成。重写项绑定新角色、
精确匹配的证据跨度、首轮说明及代码快照；配方仍无 system，教师专用说明不进入学生消息。
首轮说明需由编辑仅根据实际开场撰写，不能传入旧对话后续情节。程序限制其只到首轮生成器；
之后的用户与角色回合从新历史重生，独立审核看不到这些说明。

结果导出旧新首轮对照、完整新多轮对话、原样保留内容、自包含证据及生成代码快照。
单轮最多3次生成；多轮只完整生成一次，失败候选保留用于诊断。编辑判断明确标为 agent，
不冒充人工盲评，也不会自动批准入训。复合预览中的旧新记录不能直接作为统一训练发布包。

## 第二轮定向优化（voice-v6）

最新 [voice-v5 角色配置](../configs/amiya-ep08.voice-v5.character.yaml)使用独立工作区
`workspace/amiya-ep08-voice-v5`，配方预留 [voice-v6](../configs/amiya-ep08.voice-v6.recipe.yaml)。
本轮保持9条种子事实不变，只补训练分区中的6处表达锚点。生成前冻结 development / heldout。

- `workspace/amiya-voice-v6`：重写01、03、09、10，另10条记录及哈希原样保留。
- `workspace/amiya-voice-v6-daily`：两段新的三轮交流，分别分享雨后水珠和共同添画。
- 送货分歧多轮版本：在用户补充库存不足后，角色明确反对继续等，并承担联系工作。
- `workspace/amiya-voice-v6-style-review-v1`：汇总17段、27条回复，全部含“博士”；
  代理编辑筛出13段风格参考、4段关系/知识/功能辅助。正文、旧新对照、去称呼版本和判断一起保存。

4个固定开场的匿名模型对照为2组新版较好、2组持平；不是人工盲评或适配器效果。
09、10的单轮仍作辅助，不把自动审核通过当成风格提升。另一段补给告示扩写仍偏通用办事口吻，
且第三人“博士”的提及生硬，单列诊断，不计入上述17段。匿名对照没有提供事实材料，
导致其误认为既往龙门补给约定无依据；`fact-addendum.json`核对了验证分区原文并更正这点，
未改变风格持平结论，也没有把验证事实移入训练画像。

新增探针必须是新开场；`character-voice-preview --probes` 会拒绝与基线任一开场完全相同的探针，
包括 `--limit` 未选中的验证项。已有场景扩写应继承父记录的分区与证据，再完整重生后续回合。
本轮一次误落入 train 的验证场景扩写已隔离并重新生成，未进入筛选集或训练。
其正确分区版本仍未通过风格审核，只保留作诊断。

汇总包类型是 `character_curated_preview_review_v1`，绑定多个不可变源包、场景父子关系和逐条哈希；
它是编辑预览，不能作为生产发布包或 `character-refine-preview` 的基线直接导入。
相关回归56项通过；没有启动模型训练或自动填写人工审核。

## 每条回复包含“博士”

当前 [voice-v5 角色配置](../configs/amiya-ep08.voice-v5.character.yaml)设置
`required_reply_terms: ["博士"]`：每条实际 assistant 回复至少出现一次，包括短回复；
一条回复有多句话时不必逐句重复，也不固定放在开头。用户明确不是博士时不能叫错人，
可以自然提及博士，但不能为了凑词编造在场、既有言论或共同经历。

该规则同时进入教师生成、逐轮审核、发布检查和 B 组角色卡，学生仍只有 user / assistant。
确定性检查扫描每条 assistant 正文，用户发言、标注或另一回合中的称呼不能抵扣缺失。
试样导出也会拒绝缺词的候选，不在导出后机械追加称呼。
真实模型评分单独统计必含词覆盖率，启用规则的最终验收要求所有受检回合满足，
不会用审核模型的主观判断代替字符串检查。含有“博士”不自动提高人物相似度评分。

逐条称呼约束首次用于独立工作区 `workspace/amiya-ep08-voice-v3` 与试样 `workspace/amiya-voice-v4`；上述定向修订沿用这项约束。
旧配置与旧试样保留，缺省的 `required_reply_terms` 不进入序列化，因此旧对象哈希不变。

## 从新工作区开始

以下命令从 persona-loom 仓库根目录运行。相邻 Factory 项目需已安装，或在测试/运行环境中设置
PYTHONPATH=tool/src:../llama-factory/project/src。教师配置沿用本机已登录 CLI；
其他机器需修改 [教师配置](../configs/amiya-ep08.teacher.yaml) 的路径与可用模型。

当前使用语气配置 voice-v5 与生产配方 voice-v6；筛选预览含17段，另有1段失败诊断。
预览不是生产发布包，尚未扩量或开训。
下方 plan → generate → publish 是校准通过后的操作流程，不表示这些步骤已经执行。

~~~bash
persona-loom prepare-character workspace/amiya-ep08-voice-v5 \
  tool/configs/amiya-ep08.voice-v5.character.yaml \
  --evaluation-output workspace/amiya-ep08-voice-v5/evaluation \
  --evaluation-probes tool/configs/amiya-ep08.evaluation.yaml

persona-loom pilot-preflight workspace/amiya-ep08-voice-v5 tool/configs/amiya-ep08.voice-v6.recipe.yaml

persona-loom plan workspace/amiya-ep08-voice-v5 tool/configs/amiya-ep08.voice-v6.recipe.yaml \
  tool/configs/amiya-ep08.teacher.yaml --target-total 12 --batch-size 3

persona-loom generate workspace/amiya-ep08-voice-v5 tool/configs/amiya-ep08.voice-v6.recipe.yaml \
  tool/configs/amiya-ep08.teacher.yaml --max-new 12 \
  --factory-python ../llama-factory/.venv/bin/python \
  --model ../llm-training-assets/models/Qwen3.5-4B --concurrency 3

persona-loom character-samples workspace/amiya-ep08-voice-v5 \
  tool/configs/amiya-ep08.voice-v6.recipe.yaml workspace/amiya-samples-v6
~~~

打开 samples 目录中的 review.html，逐段核对语气、行为、原文与边界并保存草稿：

~~~bash
persona-loom import-character-samples workspace/amiya-ep08-voice-v5 \
  tool/configs/amiya-ep08.voice-v6.recipe.yaml workspace/amiya-samples-v6 /path/to/review-draft.json
~~~

这12段是用户要求的首轮校准，不会由机器代填人工意见。未全部通过时，生成入口只允许这12个槽位。
需要修改时使用新版本保留原始失败与审核记录。通过后可继续 plan --target-total 360，再 generate --resume。
人工意见与样本哈希绑定，不能用于另一角色或另一批内容。

配方按**逻辑对话数量**分配300/60；五类为60/60/90/60/30与12/12/18/12/6。
身份询问、身份切换干扰分别至少10%，边界至少20%，标签可交叉。
单轮20%、2–6轮60%、7–12轮20%；配方历史字段 token_mixture 用于初始条数权重，
发布报告另列真实监督回复和 token 分布，不能把条数比例当作 token 比例。

## 发布与训练

全部360段通过独立逐轮审核和实际编码后：

~~~bash
persona-loom publish workspace/amiya-ep08-voice-v5 tool/configs/amiya-ep08.voice-v6.recipe.yaml \
  workspace/amiya-release-v6 \
  --factory-python ../llama-factory/.venv/bin/python \
  --model ../llm-training-assets/models/Qwen3.5-4B
~~~

继续使用既有 calibration / import-calibration 进行40组风格校准与8段多轮抽查，
绑定这个新 release 的人工校准结果。旧角色的批准不能复用。

可在数据完成前查看训练配置；此时导出 do_train: false、空数据源和 preview_only 状态：

~~~bash
persona-loom character-experiments workspace/amiya-ep08-voice-v5 \
  tool/configs/amiya-ep08.voice-v6.recipe.yaml ../llama-factory \
  ../llm-training-assets/models/Qwen3.5-4B workspace/amiya-experiments-preview
~~~

训练就绪版需要显式提供 --release workspace/amiya-release-v6 和 --calibration-id <本次校准ID>，
并使用新的输出目录。默认 r16 / alpha32 / dropout0.05 / 4-bit BF16 / lr5e-5 / 2 epoch /
4096 / batch1 / 累积16 / seed42，使用现有核验过的12个语言模块，冻结视觉侧，关闭 thinking。
不挂接其他角色适配器，也不恢复其优化器。

由相邻 LLaMA-Factory 的 lf-tools import、prepare、preflight 检查实际 tokenizer、
全部 assistant 标签和最长样本显存，再启动官方训练 CLI。生成配置不会自动开训。
DPO 留待实际 SFT 失败得到定位后处理。

## 空提示验收

冻结的每个分区包括100个主会话（五类各20；长会话30轮）、40个边界案例、20个世界内任务。
development 用于选择检查点，heldout 用于最终验收。已学习事实的新问法与未学习事件分开报告。
当前知识测试覆盖的是少量种子事实，样本量在结果中显式报告，不能据此声称覆盖全部剧情。

A/B/C 使用完全相同的用户脚本。A、B 不传 --adapter；C 传本角色的新适配器。
lf-tools freeze 与 eval 使用导出的对应实验 YAML。B 的 full 角色卡只包含训练分区已核对事实，
不会偷看验证或最终测试原文；A/C 每次从全新、无 system、无预置 assistant 的会话开始。

~~~bash
persona-loom character-score workspace/amiya-ep08-voice-v5 tool/configs/amiya-ep08.teacher.yaml \
  workspace/amiya-ep08-voice-v5/evaluation/heldout /path/to/C-primary-run /path/to/C-primary-scores \
  --group C --section primary
~~~

每组分别评分 primary、boundary、regression。character-model-review 从真实 C/B 主会话生成
40组同一首轮前缀下的匿名对照与8段C组完整长对话；import-character-model-review 导入人工草稿。
character-compare 接受九个已封装评分目录，--human 指定已导入人工评审目录。

最终门槛为身份询问及长对话末尾95%、已学习事实与记忆90%、边界90%，无受检身份切换、
严重虚构既有经历或输出截断；人工40组胜/平至少80%、8段长对话通过。单独报告世界内任务表现、
分项样本量及首次漂移位置。未训练、未运行或缺少人工判断时，model_accepted 始终为 false。

## 新增其他角色

复制配置并修改角色ID、别名、世界、时间点、关系、场景与独立评测主题；替换资料清单和确切事实选择。
同一种剧情格式复用解析器。其他作品的语法需要新适配器；不能用通用正文抽取猜测分支或说话人。
每个 CharacterPack 版本使用独立工作区、画像、教师缓存、评测及适配器。

兼容性通过新增可选字段实现：旧 EvidenceItem / BehaviorPack / ScenarioPlan / Recipe 在字段缺省时
不输出新字段。现有文件、已发布对象与内容哈希不会被迁移重写。

