# 工作台运行协议

## 组件与数据

src/persona_loom 提供角色与版本索引、五层工作台、Codex CLI／OpenAI 教师、独立检索和持久任务编排。
src/persona_data 继续提供原有采集、证据、逐轮生成、独立审核及导出契约。
src/lf_tools 是迁入的编码审计、显存预检、模型登记及评测工具。
正式训练执行外部 llamafactory-cli train train.yaml，没有新增训练循环。

默认资产根为仓库同级的 llm-training-assets，可通过 LLM_TRAINING_ASSETS 指定。
任务根默认为 workspace/app，可通过 PERSONA_LOOM_HOME 指定。
旧路径由 lf_tools.paths.recorded_path 兼容解析；旧记录不原地改写。
旧 CLI 和 tool/src/persona_data 相对符号链接保留。Windows 原生 Python 不承担训练。

应用在 .venv-app，GPU 运行于 Factory 的 .venv。GPU 子进程不接收 OpenAI / HF 密钥。
网页只监听本机。首次启动在任务根的 settings 目录创建 api.local.json。
后台在相关阶段启动时读取本地文件，空值回退到 OPENAI_API_KEY 和 HF_TOKEN 环境变量。
在 WSL 中，若已配置的 HTTP 代理只在 Windows 回环地址监听，联网工作进程可借用 Windows 的 Node.js 连接该代理。转发端口仅监听本机，随本次工作进程释放。
整个 settings 目录禁止通过网页下载。凭证保留在本机。关闭网页后，阶段工作进程继续运行。

新建角色后在「数据集构建」登记来源。来源保存与采集分别提交，AI 搜索指引由专用检索管线执行。

工作台在 `datasets/dataset-objects.sqlite` 里共享保存各版本的内容。每个版本目录里的 `dataset-snapshot.json` 记录父版本和各文件的 SHA-256。JSONL 按原始行去重，资料和审核回执按内容分块去重。修改一条样本时，其他样本可以在父版、分支和训练分区之间复用。

新建版本自动使用增量存储。旧工作区可以先用 `--dry-run` 在临时目录实测压缩后的大小。正式迁移前，关闭工作台和后台任务，备份工作区。迁移会逐版校验并回收对应的完整副本，中断后可重复执行。外部训练运行引用的原文件继续由该运行管理。需要还原某一版的全部文件时，可用 `checkout-dataset` 导出到新目录。

```sh
persona-loom roles compact-datasets --home workspace/app --dry-run
persona-loom roles compact-datasets --home workspace/app
persona-loom roles checkout-dataset ROLE_ID VERSION_ID ./dataset-export --home workspace/app
```

备份工作台管理的版本历史时，请先关闭工作台和后台任务，再一起保存工作区的 `runs.sqlite` 和整个 `datasets/` 目录。

默认工作区首次初始化时自动登记本机可识别的历史资产。需要重新扫描时运行 persona-loom roles import-history。

## 角色接口

网页和 CLI 共用 `Workbench.workspace`。HTTP API 和 Gradio 监听相同的本机端口，角色资源前缀为 `/api/v1/roles/{role_id}`。用 `GET /api/v1/roles` 获取角色 ID。

| 方法和路径 | 请求或结果 |
| --- | --- |
| `GET /sources`、`POST /sources`、`PUT /sources/{id}` | 单条输入含 `kind` 和 `value`。类型为 `url`、`guidance`、`file`、`directory`。本机文件上传使用 `POST /sources/upload` 的 `file` 表单字段 |
| `GET /sources/{id}` | 快照及子文档。用 `snapshot` 指定历史采集，`document` 读取指定文档及引用 |
| `POST /dataset-runs`、`GET /datasets` | 提交 `source_ids`、可选 `excluded_sources` 和预算。采集成功后确认生成试样，完整数据经确认登记版本 |
| `GET /versions`、`POST /training-runs` | 提交 `dataset_id`，以及 `base` 或 `parent_version`。调整 `epochs`、`learning_rate`、`effective_batch`、`lora_rank`、`lora_alpha` 和 `cutoff_len` 后先执行真实预检 |
| `GET /eval-suites`、`POST /eval-suites/import` | 导入请求含 `name`、`jsonl` 和可选 `evidence_dataset`。第一次返回预览与错误行，第二次将预览 ID 填入 `confirm` 后冻结 |
| `POST /eval-runs` | 提交 `version_id`、`suite_id` 和 `split`。模型调用选项与网页共用 |
| `GET /assessments`、`GET /assessments/{id}` | 测评记录、实际回答、逐题判断及原始依据 |
| `GET /assessment-series` | 指定 `version`、`suite_id`、`split`、`metric` 和 `mode=versions` 或 `time`。每个分组返回点、报告 ID、分子分母及可连线关系 |
| `GET /runs`、`GET /runs/{id}` | 角色任务列表与阶段详情。对 `/runs/{id}/approve` 提交当前 `fingerprint`，用 `resume`、`cancel` 恢复或取消 |

三个运行入口接受可选 `request_id`。网络重试时复用同一标识即可找回本次任务。CLI 的 `persona-loom roles run ROLE dataset|training|evaluation REQUEST.json` 接受与网页相同的输入字段。

## 检索和确认

每个角色有数据集构建、后训练和测评三个页面。页签展示当前阶段所属的待办和历史记录。
原作范围和默认对话对象是数据准备的可选项，分别限定剧情知识与默认称呼关系。

角色候选仅用于消歧，不作为训练事实。角色确认后才进行搜索和原文采集。
关闭联网补充时不会执行搜索，只读取明确提供的链接和文件。
搜索响应只提供线索；训练证据必须能在采集原文的精确跨度中找到。
TXT、Markdown、PDF、JSONL、SRT、VTT 可作为本地参考；JSONL 必须是原有 Document
资料记录格式（包含来源和正文），训练用 messages JSONL 不能冒充资料。

默认最多 2 轮搜索、读取 40 个候选来源。失败、上限之外的链接、资料缺口均进入报告。
原文完整重复和长文本近重复会归组；无明确说话人的文本不能成为角色表达示例。
社区讨论、未知来源、冲突及知识边界不明的证据会排除出可用集合。
通过“修改输入并创建新版本”调整来源、排除项或检索上限；原版本保留。
修订按变更字段定位第一个受影响阶段，复用前面已校验的产物与确认记录。
修改参考来源从资料阶段开始，调整训练／验证数量从数据阶段开始，调整训练轮数或上下文长度从预检开始。
独立数据任务在资料阶段冻结证据，底座解析和重新编码由后训练任务执行。旧一体化任务仍按其既有阶段恢复。
API 预算变更沿用已经完成的产物并继续当前阶段，待确认的阶段仍由用户确认。
新任务会自动选中，并显示复用阶段及下一步；相同的 API 请求可以命中缓存。

来源组在抽取前固定为 train / validation / test。首版要求三个分区各有事实与明确归属的
表达证据，因此一个独立来源通常不足以开训。宁可展示缺口，也不让教师补写原作资料。
角色配置仅从训练分区总结；生成和审核不提供联网工具。
试样通过后计入训练总数；审核失败最多生成 3 次，保留失败回执后停下。
逐题审阅可以打开问题、对话、独立审核结论及其引用的原文。
新工作台对逐轮审核使用严格结构约束。审核回执协议最多尝试 3 次，次数随运行和协议版本持久保存；
重启不会清零。旧 CLI 继续保留原有结构化接口。

SQLite 保存阶段、工作进程身份、事件和确认记录。确认绑定运行输入、结果及产物 SHA-256；
原文、证据包、冻结评测和训练清单发生变化会阻止下一阶段。
同一阶段不能重复领取执行租约。状态为 pending、running、awaiting_approval、
failed、interrupted、cancelled、completed。PID 和启动时间一起判断进程身份。
“恢复”只继续当前阶段；训练缺少优化器、调度器和 RNG 状态时不会假称断点恢复。
需要续训原检查点时在原任务恢复。修订任务使用新的训练输出目录，
如可复用预检则读取原预检回执和编码数据。新版本的发布仍单独确认。

## 训练与评测

底座下载先解析成具体 Hub commit；本地模型登记配置、tokenizer 和权重哈希。
本机默认底座为 models/Qwen3.5-9B。4B 和 9B 都使用 qwen3_5 模板，其他模型按配置识别，必要时可指定 Factory template。
先尝试 LoRA，再在实际 OOM 或余量不足时尝试 4-bit QLoRA。
使用完整编码长度和最长样本执行真实训练步；样本过长会报错，不静默截断。
默认 rank 8、alpha 16、lr 5e-5、2 epochs、有效 batch 8、seed 42、cutoff 4096。
从指定版本续训会校验父 LoRA 与底座指纹，使用新优化器和独立输出目录。重载并确认后以事务推进分支头，竞争失败的版本可另建分支。每个 epoch 验证和保存，按最低验证损失选检查点。行为评测不用于选模。

开发和留出题在数据生成前冻结，Factory 协议在训练前冻结。
按身份、事实、表达、关系边界、记忆、回应和通用正确性保存逐题审核和实际回答。
默认所有自动维度通过且无空回答、截断或循环才标记自动门槛通过；
这一规则不等于人类确认角色相似度。执行完成、自动通过和用户接受分别存储。
工作台试聊使用空 system 和模型保存的 Factory 模板。点击「启动试聊」后，独立进程加载一次底座与 LoRA，多轮对话共用该进程。切换版本使用「切换并启动」。关闭工作台服务或点击「停止试聊」会卸载模型，并释放与训练共用的 GPU 锁。聊天记录按角色和版本保存。

试聊保留自然的结巴和口头强调。若回复陷入长串循环，工作台用同一段对话重新生成一次，重试时将重复惩罚设为 1.18。若重试仍在循环、返回空文本或耗尽 384 个生成 token 才结束，界面会提示本轮失败，下一次提问沿用上一次成功的对话历史。

复读检查覆盖两种情况：达到长度上限且结尾高度周期性，或在回复任意位置连续重复同一段短文本（周期最多 24 个字符，至少 8 遍且覆盖至少 48 个字符，忽略标点和空白）。正常回复沿用原解码设置。

语义评分口径独立版本化；no_identity_v1 仅约束学生输入没有角色提示词，仍按目标角色评身份。
审核只接收一次完整实际对话，原始逐轮输入另行保留。评分口径若在看过回答后修订，明确标记，
保留旧评分并对所有比较对象按新口径重评，不再声称独立终验。
若评分引用省略了粗体符号，按原始回答恢复引用；无法对齐的回执保留，并补审一次，
用实际助手回合定位引文。历史模型的语义评分出错时可以恢复，不会把失败误记为已完成对照。

最近的同角色同底座完成运行作为历史基线，按本轮协议重跑，明确标记回归对照。
异世界情绪的已有 v9 使用指针也可作为基线，原验收结论保留。
不能加载旧模型时只显示历史结果，不计算分差。共享 GPU 文件锁串行控制训练和推理。

## 调用预算与故障

本地 Codex 使用独立的无工具结构化调用，记录技能、输入、证据和用量回执。OpenAI Responses 结构化输出保留独立生成／审核请求与实际 token 用量。
限流、网络失败和部分服务错误最多 3 次传输尝试。拒绝、不完整和结构错误不会被接纳。
每次物理请求预留输入字节数、结构描述与输出上限，未知用量保留预留值，重启后不清零。
联网搜索的服务侧工具 token 无法在请求前精确知道；预算不是账单报价，也不是费用保证。
页面展示请求规模和本轮上限。预算不足会停止；增大预算需建立新的修订运行。

## 发布

评测后生成仅含 LoRA、必要 tokenizer／模板、底座绑定、配置摘要和模型卡的包。
不会加入原文、密钥、底座权重或优化器。模型卡说明本地底座 revision 未知的情况，
不将本地指纹伪装成 Hub revision。
可以确认本地资源包并结束任务，或从任意可用版本直接导出。如果需要上传，先确认目标、可见性、版本及清单。默认私有。
每版使用 release-版本 分支；已有版本不覆盖，仓库 main 不变。
上传携带父 commit 防止并发覆盖，之后逐文件校验远端 commit 并保存回执。
中断后只有内容完全一致才接受已有上传结果。使用该分支或回执中的 commit 加载模型。

## 仍需在线验收

真实 API 检索、生成及语义评测需要用户在本地配置可用模型和密钥。
真实 HF 上传需要发布页目标确认及写入 token。
未配置凭证时，离线契约测试与真实 GPU 烟测不能替代这两项验收。
本机五层工作台的真实验收记录见[角色工作台实机验收](history/2026-11-18-role-workbench.md)。
