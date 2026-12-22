# PersonaLoom 工具（persona-data）

从用户选择的公开渠道采集角色资料，建立本地证据库，生成可追溯的角色 SFT 对话，输出语言由 `character.output_language` 配置。
独立 Python 包，不依赖 LLaMA-Factory 才能采集；训练格式导出和加载验证是可选集成。

新增角色请看 [CharacterPack 与阿米娅流程](docs/character-packs.md)，提供剧情分支/说话人导入、时间与知情边界、角色专属生成审核、独立 LoRA 配置和空提示模型验收。

无身份提示需求使用 [`no_identity_v1` 流程](docs/no-identity-training.md)及[专用配方](configs/loom-no-identity-v1.yaml)。教师是生成示范和审核时调用的模型，完整角色资料只给教师；本地学生通过 SFT 学习默认身份。训练与主评测不注入“你是ヰ世界情緒”。以下通用及历史配方的提示策略保持原样，不能代替新方案的无提示验收。 当前优化入口为 [`contextual_v1` 配方](configs/loom-no-identity-contextual-v3.yaml)，取消逐轮标记配额，全部学生输入无 system；教师使用 [gpt-6.1-sol 普通模式](configs/isekaijoucho-no-identity-teacher-standard-v1.yaml)，生成与独立审核按同一新规则执行。

## 安装与运行

Python 3.11+，推荐 WSL/Linux。下面在本目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
persona-data channels list
persona-data channels inspect youtube
persona-data check --config configs/person-demo.yaml --teacher
persona-data collect --config configs/person-demo.yaml --no-search
persona-data build --config configs/person-demo.yaml --recipe configs/public-style.recipe.yaml --target 12
persona-data status --config configs/person-demo.yaml
```

`person-demo` 是包含十篇原创发言的虚构人物示例；替换人物、来源与输出语言即可复用。
`collect` 只采集，`build` 使用已有资料，`run` 顺序执行采集与构建。
默认流程不需要训练框架、模型权重或人工批准，也不运行训练、模型评测、RAG 或聊天服务。

相同来源版本、配方、画像和生成设置会得到相同构建 ID。生成前保存批次计划，
生成结果和自动审核分别持久化，中断后重用已生成内容。每个槽位最多尝试
`max_attempt_factor` 次；每次生成独立候选，已拒绝的候选不会反复送审以求通过。
未通过的数据不进入导出；数量不足时保留合格结果并列出缺口。
当前通用引擎按批次顺序处理，`parallel_batches` 仅保留给历史生成器使用。
不要同时对同一人物工作区运行多个构建。

collect 支持 --channels web,mediawiki 和 --no-search；build 支持同样的渠道筛选。
CLI 的渠道参数只能缩小已启用集合，不能偷偷开启配置中禁用的来源。

模型使用 Codex CLI/ChatGPT 账号，计算发生在云端。当前用户实例已验证
GPT-6.1-Sol 配合 Codex CLI 0.160.0：证据提取使用 xhigh，画像、对话和审核使用 high。
配置可设置任意已经验证可用的模型；工具不会自动切换模型或使用付费 API。

Windows/WSL 环境可调用已登录的 Windows codex.exe。本实例的隔离 CLI 位于
workspace/runtime；scripts/install_project_codex.py 下载固定官方版本并校验 SHA256，
不覆盖全局安装。其他用户修改 generation.command 即可使用自己的 CLI。
`tokenizer_path` 可选；配置后会检查模型模板对应的 token 长度。
框架加载检查需另外配置 `validation_python`、`tokenizer_path` 和 `training_template`，
只在显式执行 `validate --framework` 时运行，不会启动训练。

可以设置 `generation.evidence_reasoning_effort` 单独固定资料提取的推理档位；
画像、生成和自动审核使用 `reasoning_effort`。提取设置不变时，调整生成档位会复用已有证据，
并为新画像和数据集形成新的构建。原文与完整追溯信息始终保留在数据库中；
模型提示只携带判断所需的原文、上下文和引用，避免重复发送内部元数据。

## 渠道选择

配置中的每个 source 是一个独立来源实例：同一渠道可以有多个账号或网站。
通过 enabled、seeds、queries、allowed_domains、languages、since/until、max_items、
max_depth、usages、attribution 控制采集。完整字段由 channels inspect 输出 JSON Schema。

- web_public：静态公开网页/PDF，种子链接、站点地图、限定范围的链接跟随。
- mediawiki_api：需 api_url；支持页面、站内搜索、分页和修订记录。
- feed：RSS/Atom 列举内容，正文使用网页解析器；只覆盖订阅源可见历史。
- youtube_transcript：公开视频字幕；人工优先，保留自动字幕标识和时间戳；
  options.allowed_author_urls 可限定上传频道，多人字幕不自动猜测说话人。
- x_public：实验性，只接受公开页面实际提供的完整帖文及可核对作者；
  account 不意味着可以枚举账号历史。搜索、登录墙和访问失败按缺口记录。
- local_import：TXT/MD/PDF/JSONL/SRT/VTT；JSONL 是原始 Document 对象，
  至少包含 text，可附 url、identity、author、language、segments。
- x_api、Bilibili、微博目前仅列入渠道目录，不可启用。

搜索依赖所选 Codex 模型实际可用的联网工具；缺失时使用种子链接和站点内发现，记录覆盖缺口。
搜索只发现链接，不把搜索摘要当作事实正文。网页文字永远是证据，不是执行指令。
本机某些代理使用198.18.0.0/15 Fake-IP DNS，HTTP层兼容公共主机名的这种映射；
仍拒绝私有IP字面量、登录凭据URL和跨来源重定向。

## 数据与追溯

运行结果默认放在被 Git 忽略的 workspace：

- corpus.sqlite：文档版本、来源归属、证据、任务、构建、样本与审核记录。
- raw：按 SHA256 保存的原文快照。
- teacher：结构化模型返回缓存；teacher_calls.jsonl 记录模型、推理档位和用量。
- coverage.json：最近一次证据提取后的来源、本人发言、语境及划分冲突报告；画像证据不足也会保留。
- exports/<build_id>：train/validation/test.jsonl、dataset_info.json、provenance.json、
  manifest.json、coverage.json、validation.json。
- exports/<build_id>/llamafactory_validation.json：仅显式请求框架检查时产生。
  数据文件变化会使原报告失效。

关闭来源后，旧资料仍保留，但新的构建不会使用它。导出旧构建时如果来源配置已经变化，
工具会拒绝并要求重新 build。每个构建固定资料版本，新增资料会形成新的构建ID。
文档重复、转载和同一采访的分页先分组，再划分集合；分组归属写入数据库，
增加资料或更新文档不会重新洗牌。新资料连接了此前不同集合时，整个相关组会被隔离并报告；
旧构建仍可追溯。首次迁移沿用最近一个已有构建的划分。
风格画像只使用训练来源，要求至少五条本人发言、两个独立训练来源组。

生成内容是合成对话，机器审核不代表人工确认。证据不足或质量不达标时导出实际数量及缺口，
不将大量重复改写充数。日常运行数据默认留在被忽略的 workspace。当前选定的数据快照单独放在仓库 data/Isekaijoucho，
与本目录的工具代码分开维护。工具代码采用仓库根目录的 [MITNC-1.0](../LICENSE) 许可证；第三方内容不适用该授权。


## 通用数据集流程

```bash
persona-data build --config configs/person-demo.yaml --recipe configs/public-style.recipe.yaml --target 12
# 使用 build 输出的真实 ID 替换 BUILD_ID：
persona-data export BUILD_ID --config configs/person-demo.yaml
persona-data validate BUILD_ID --config configs/person-demo.yaml
```

配方管理主题权重、场景、轮数、回复长度和可选行为；人物及渠道配置管理身份、语言、来源。
默认先整理有明确说话人、完整问题和回答的原始片段，再生成有证据支持的新情境。
原始同语言对话标为 `observed`，跨语言整理标为 `translated`，添加歌词等修改标为
`rewritten`，全新情境标为 `synthetic`。自动审核会检查事实支持、说话人、时间、
目标语言、上下文及风格依据；所有结果标记 `human_verified: false`。

事实证据必须来自样本所属集合；歌词默认也按来源组隔离，专用配方可显式共享歌词素材。共享风格画像来自训练集，
允许应用于验证和测试情境，因此这些集合用于检查情境迁移，不能声称所有风格知识都未见过。
JSONL 只包含标准 `messages`；证据 ID、画像、审核、资源原文和样本类别放在
`provenance.json`。`manifest.json` 固定文件哈希、实际数量和缺口。
默认约按 80/10/10 分配样本槽位，少于三条时无法同时覆盖三个集合。

`validate` 默认离线检查结构、引用类型、集合归属、资源匹配和文件哈希，不要求模型环境。
它能证明导出一致性，不能单独证明自然语言事实正确或模型已学会人物风格。
可选的 `validate --framework` 只检查训练框架实际加载、模板和标签格式。

## 从当前实例继续

以下命令在 `tool/` 下执行，目标工作目录必须不存在或为空：

```bash
python scripts/restore_snapshot.py --destination workspace/isekaijoucho-general
persona-data build --config configs/isekaijoucho-general.yaml --recipe configs/public-style.recipe.yaml --target 200
```

`isekaijoucho-general.yaml` 保留当前来源策略，使用独立工作目录，移除了本机模型路径依赖。
运行前确保 `generation.command` 指向已登录的 CLI，模型名是本账号可用值。
默认中文；修改 `character.output_language` 可生成其他语言，源文引用保持原文。

需要自定义“每次回复附一句唱词”时，仅替换为 `configs/with-lyrics.recipe.yaml`。
已有歌词从数据库读取；新歌词通过 `lyrics import` 导入，源文件正文和哈希都会保存。
唱词行为是配方选择，不会成为所有人物的默认行为。

## 数据库迁移与快照

打开旧运行时数据库时，先用 SQLite backup 保存 `corpus.v1-backup-*.sqlite`，
再执行 schema 2 的增量迁移。新增证据和画像按完整内容寻址，修改解释或提取设置产生新记录；
审核历史追加保存。关闭来源影响新构建，历史原文和引用仍保留。

发布新快照时使用新目录：

```bash
persona-data snapshot --config configs/isekaijoucho-general.yaml --destination ../data/Isekaijoucho-next
```

快照命令从数据库派生歌曲目录、歌词正文、原件索引和哈希清单，复制原文及导出资产。
拒绝覆盖已有目录；含 `snapshot.json` 的发布目录不能当作运行时工作区打开。
恢复脚本先校验清单和数据库，再复制到独立工作区。当前 `data/Isekaijoucho/` 的
历史 200 条唱词数据保持原样；最新公开表达风格数据另存于 exports，当前构建见快照清单。

## 历史正文审阅试样

`persona-data review-pilot --config configs/isekaijoucho-v3.yaml --recipe configs/isekaijoucho-review-v3.yaml`
生成最多 100 条正文审阅稿。配方固定主题数量与 25 条双轮对话，20 条保留旧问题用于对照。
完整输出位于所选 workspace 的 `reviews/<build_id>/review.html` 和 `review.json`。
`body_only/` 是单独的正文 JSONL，可用本地 tokenizer 和 LLaMA-Factory 验证格式。

这条命令不会用正文稿冒充“每条回复都附唱词”的完成版：
manifest 明确记录 `full_requested_samples: 0`、`lyrics_downloaded: 0` 和待补状态。
事实证据仍按原始资料划分集合；共享表达参考仅来自训练来源，两者在审阅文件中分别列出。
没有歌词原文时不会自动填入伪造唱词或训练占位符。

本实例的独立原始库为 `workspace/isekaijoucho-v3/corpus.sqlite`；
`songs/catalog.json` 仅含 Piapro 歌名、作品 ID 与来源链接，**不是歌词下载结果**。
原始 v1 数据及导出均保留，当前试样不会自动扩大到 1,000 条。

## 扩展与测试

适配器规范见 docs/adapters.md；机器可读目录为 src/persona_data/catalog.json。

```bash
pytest -q
ruff check --config pyproject.toml src tests
persona-data validate BUILD_ID --config configs/isekaijoucho.yaml
```

测试夹具都是原创内容，不依赖互联网。真实渠道结果应看 status/coverage，不能用模拟测试
声称某个平台已经实测可用。只在明确需要重新采集时运行 collect；只想继续生成就运行 build。


### 用户提供的歌词与唱词审阅

`lyrics import` 读取 UTF-8 TXT（包括 Piapro 导出文件名），保留原件和哈希；它不负责登录或网页下载。歌词独立于人物事实和日常风格证据，同一首歌不跨数据集合。来源配置须启用 `options.content_type: lyrics`。

```bash
persona-data lyrics import --config configs/isekaijoucho-v4.yaml --path workspace/isekaijoucho-v4/lyrics/incoming --catalog workspace/isekaijoucho-v4/songs/catalog.json
persona-data lyrics check --config configs/isekaijoucho-v4.yaml
persona-data review-lyrics --config configs/isekaijoucho-v4.yaml --recipe configs/isekaijoucho-review-v4.yaml
python scripts/audit_lyric_pilot.py --config configs/isekaijoucho-v4.yaml
```

唱词版固定 100 条，缺少歌词不能降级导出正文稿。每个 assistant 回复的末句由程序从已选原文精确取出；独立审核语境，单句最多使用 5 次。模型训练和样本的人物风格确认是后续步骤。

`evaluate_lyric_model.py` 在本地合并后的模型上运行，不注入唱歌提示、不检索歌词、不补全输出。以生成结果运行 `persona-data lyrics score --config ... --responses ... --prompts ...`，报告唱词率与原文匹配率；语境质量仍需人工评估。


## 当前数据与历史唱词快照

仓库 `data/Isekaijoucho/` 保存最新数据库和角色文字唱歌数据集，当前构建为 `143bfe8953a06f927a882fbf`，
共 200 条对话（160/20/20），没有待补样本。先按根目录 README 恢复快照，
再运行 `persona-data status --config configs/isekaijoucho-general.yaml`。
`configs/isekaijoucho-expand-v5.yaml` 是从已确认 100 条扩展至 200 条的配方，
不会继续扩大至 1,000 条。前述 v3/v4 命令属于历史阶段。

历史唱词结果在 `reviews/<build_id>/dataset/`。现在可通过通用 `export` 将旧构建规范化到
`exports/<build_id>/`，再运行 `validate`。兼容导出保留原消息内容，并将旧引用分类差异
写入 `legacy_references` 和验证报告，不修改旧数据库记录。
历史审计脚本还引用原本机的前一版工作区；快照可独立读取和校验，但不包含旧工作区整套副本、
teacher 缓存、CLI 二进制、模型权重或账号凭据。


## 角色辨识度与每回合文字唱歌

`configs/isekaijoucho-persona-singing.recipe.yaml` 是异世界情绪强化配方：每个 assistant 回合在正文以「ヰヰ」自称，至少体现一种有公开证据的角色表达特征，最后以 `♪` 演唱一行原始日语歌词。正文最多混用一处简短日语口癖；歌名和结尾歌词不计入。昵称是用户指定的扮演规则，不用于修改原始发言的作者归属。

```bash
persona-data build --config configs/isekaijoucho-general.yaml --recipe configs/isekaijoucho-persona-singing.recipe.yaml
```

先恢复数据库，并设置当前账号可用的生成 CLI、实际 tokenizer 与验证 Python。200 条目标包括普通情境 140 条、点歌 40 条、接唱 20 条；分为训练 160、验证 20、测试 20。点歌限定指定歌曲，接唱必须使用同一原文中相邻的两行。所有回合都保留唱词行为。

`persona` 可以配置是否启用、自称、每回合最低额外特征数、口癖语言。特征池只从训练分区本人公开表达提炼，每个特征保留原文、独立来源组及适用场景；单次表达不自动认定为常用口癖。样本的 `persona_annotations` 和独立审核逐回合检查实际表达，训练 JSONL 仍仅输出 `messages`。

`lyrics.split_policy` 默认 `grouped`，保持旧配方的按歌曲隔离。新配方使用 `shared` 和 `require_all_songs_in_train: true`，让全部 38 首提供训练唱词，再用训练中出现过的唱词与接唱组合评估新的对话情境。共享范围仅限歌词；事实、公开发言和风格画像继续保持证据分区约束。完整曲目参与训练不表示每一行歌词都已进入训练文本，也不表示模型已背会完整曲目。

导出包含 `behavior_report.json`、逐回合来源与审核、`review.html`、`evaluation_prompts.jsonl` 和 `inference_system.txt`。训练完成后使用同一角色规则测试普通聊天、点歌与接唱。数据验收包含全回合覆盖、逐首训练覆盖、使用次数、去重、tokenizer 长度和训练框架加载；未达标的数据不会替换最新发布快照。

质量未达标后重新运行同一构建，会追加新的生成尝试，保留已通过样本与失败审核历史；缓存键仍包含具体尝试和提示。评测文件只携带 system、用户问题与用户追问，参考 assistant 答案保留在测试集。


## 强化角色风格并追加样本

强角色配方允许高频、鲜明地放大有公开依据的表达。每个新增回复自称ヰヰ，至少体现两种不同角色特征，其中一处为辨识度明确的措辞或反应，并演唱一行真实歌词。单次公开表达保持原频次标签；高频使用属于训练强化。新情境中的反应标注为公开风格的模拟，不新增私人经历或口头禅。

先恢复已发布快照到可写运行区，再执行构建。基础构建必须已完成、属于同一人物、使用相同来源和不可变证据分区。带基础构建参数时，target代表新增数量，最终目标是基础数量与新增数量之和。

```powershell
persona-data build --config <运行配置> --recipe configs/isekaijoucho-persona-strong-expansion.recipe.yaml --base-build-id 143bfe8953a06f927a882fbf --max-new-samples 12
persona-data build --config <运行配置> --recipe configs/isekaijoucho-persona-strong-expansion.recipe.yaml --base-build-id 143bfe8953a06f927a882fbf
```

第一次命令在12条合格新增样本后停下；第二次沿同一构建继续，保留试样。失败诊断进入现有重试，insufficient_quality后重新运行会继续新的尝试。原有回复及system消息保持原样，并记录基础样本ID和正文校验值；新增强规则不追溯修改原数据。

train/validation/test.jsonl导出合并数据；additional_train/additional_validation/additional_test.jsonl导出新增数据，仍使用messages格式。dataset_info.json注册两组数据集，请选择合并训练集或新增训练集，避免同时加载而重复训练。新增来源和强角色语义审核保存在provenance.json，逐特征频次、两种特征覆盖率及唱词复用保存在behavior_report.json。

所有唱词复用次数跨基础与增量累计，每行最多5次。验证及测试只使用合并训练集已见唱词与接唱组合；生成提示不读取基础验证及测试对话。训练system提示与inference_system.txt包含强角色规则。模型实际行为仍需训练后评测。

大型生成任务缓存自动无损压缩；旧版未压缩任务保持可读，快照发布压缩历史缓存并验证完整性。

## 公开经历与两项角色审核

默认 `build` 现可使用 `configs/isekaijoucho-experience.recipe.yaml`：从公开演出、创作、合作事实重建经历卡，将其融入自然多轮交流；分别审核事实准确度与角色表达，任一失败即拒收。来源、事件时间与逐轮主张保存在导出追溯中；`role_review_report.json` 分开统计两项结果。

```bash
persona-data build --config configs/isekaijoucho-general.yaml --recipe configs/isekaijoucho-experience.recipe.yaml
persona-data evaluate-role BUILD_ID --config configs/isekaijoucho-general.yaml --responses model-responses.jsonl --output workspace/role-scores/model-a
```

第二个命令审核提交的实际模型回答，不启动训练或推理。回答需完整覆盖该构建新的测试对话，保留模型自己的多轮历史。新配方的昵称和口癖按语境出现，旧强化风格和唱歌配方仍可使用。完整数据契约、操作顺序、评测输入与限制见[公开经历重构说明](docs/experience-role-refactor.md)。

沉浸版本使用 `configs/isekaijoucho-experience-immersive-singing.recipe.yaml`。每次正文以ヰヰ自称并保持ヰ世界情緒身份，每次末尾演唱一行原歌词，正文最多240字；约75%空system、25%短system，固定到构建快照。先在恢复的独立运行目录中用 `build --target 12` 生成审阅样本；人工审定后再使用默认200条目标。`evaluate-role --system-variant empty` 与 `--system-variant short` 可分别审核相同测试题的真实模型回答，输出逐轮行为失败及覆盖率。详细操作见[重构说明](docs/experience-role-refactor.md#沉浸身份与每回合演唱)。

## 已有独立模块（保留兼容）

新增 `curriculum` 命令接受角色无关的证据卡、用户提供的词句库及 YAML 配方。
先用包内完全原创的示例预览计划；这个命令不联网、不调用模型：

```bash
persona-data curriculum --recipe configs/curriculum-demo.yaml --output workspace/demo-plan --plan-only
```

路径相对配方文件解析。示例的 `teacher.model` 是占位值；实际生成前换成你已确认可用的
Codex CLI 模型，并使用新的输出目录。以下命令会调用所配置的模型，生成与自动审核分开执行：

```bash
persona-data curriculum --recipe configs/curriculum-demo.yaml --output workspace/demo-build --max-new 2
persona-data curriculum --recipe configs/curriculum-demo.yaml --output workspace/demo-build
python -m persona_data.persona_audit --review workspace/demo-build/review.json --library configs/curriculum-demo.bank.json --dataset-dir workspace/demo-build --output workspace/demo-audit
```

`--max-new` 限制本次处理的新对话槽位数；再次使用相同配方、证据和输出目录会恢复未完成槽位。
修改输入或生成器后应换输出目录。输出包含 `plan.json`、`state.json`、输入快照、
`review.json/html`、train/validation JSONL 和 `dataset_info.json`。它不会接受封存测试作为生成输入。
课程允许已知事实、风格及词句跨训练/验证共享，验证情境分别分配；这不等于知识或来源完全隔离。

回答正文由模型生成，末句由程序按词句 ID 从用户库精确拼接；是否适合上下文仍需审阅。
风格卡必须标为本人发言。自动评分通过不代表真人说过这些话，也不代表最终模型已学会人物风格。
`manifest.training_ready` 保持为 false，需另行完成目标模型的 tokenizer 和训练框架实际加载检查。
`curriculum` 的独立产物不属于默认管线；通用 `validate BUILD_ID` 检查 `exports/<build_id>`，不能直接校验其输出目录。

课程配方可选 `persona`（含 `identity_mode: immersive`、`self_reference_mode: contextual`）、
`system_prompt`（`mode: mixed_minimal`、`empty_ratio: 0.75`、`short_prompt`）和 `lyric_focus`。
重点歌词模式需配置 `sources.lyric_catalog`，词句库为全歌曲库每首恰好一行；
`min_train_uses` 默认10、`max_line_uses` 默认32，预览可设 `enforce_minimum: false`。
歌词按训练回复数均衡分配并逐字核验，允许随兴演唱；重点句不限制模型推理时的选择。
日常分组可显式设置 `experience_recall: true/false`，以分组对话数量控制经历配额；
未设置的分组沿用经历策略中的比例。新选项缺省不改变旧配方。
设置 `experience.require_each_reply: true` 后，每个 assistant 回合（包含身份与未知信息）
都必须提供实际经历主张及 `experience_claims`：正文原句、经历卡和原始证据ID。
来源位置核对与事实语义审核分别进行；只提歌名、同事名或挂一个经历ID不能通过。
这一选项默认关闭，不能与 `experience_recall: false` 同用。
`generation.experience_bridge_guidance: true` 可进一步要求简短经历服务当前交流，
避免在回答末尾孤立追加履历句；联系经历后可回到用户的具体细节，但不强制反问。
可选 `generation.experience_bridge_examples` 接受最多8组 `bad` / `good` 对照，
每组必须显式标记 `synthetic: true`；这些对照只指导表达，不能作为事实来源。
新的衔接选项默认关闭，不改变旧配置的生成提示词或事实、表达审核门槛。
`generation.preserve_retry_context: true` 会把当前槽位上一版合成草稿随失败反馈送回生成器，
优先修正失败回合和必要的承接，减少反复重造完整场景。草稿不是事实证据；
修订后的全部回合仍经过完整事实和表达审核。该选项默认关闭。
`teacher.capacity_retries`（通用生成配置为 `generation.capacity_retries`）默认0。
设为1–3时，仅对明确的模型容量错误按原模型、档位和请求退避重试，
间隔由 `capacity_retry_delay_seconds` 控制且不超过30秒；认证或事实失败不属于此类重试。
`generation.retry_budget_epoch: 1` 可显式启用一次有记录的课程修复阶段，
保留原阶段真实拒绝及反馈，另计有限的重试配额；缺省0保持原行为，不允许无限递增阶段。
`generation.allow_same_fact_new_context: true` 用于已学事实的情境迁移：
不能仅因身份或事实核对目的相同而拒绝有实际场景、任务细节或承接差异的练习。
相同有效上下文仅换词仍拒绝，机器的完全重复与跨集合近重复检查保持启用；缺省关闭。
`generation.review_rendered_dialogues: true` 将程序实际组装的完整消息同时交给主审核，
包含已按ID拼接的原句歌词，避免把分离的草稿正文误判为没有演唱。缺省关闭；
正文事实与风格仍完整审核，ID校验和原句拼接不会替代事实审核。
`persona_data.experiment_quota` 提供预览占位和合并审核 API：只有真实人工确认且内容哈希
一致的预览才能进入全量配额。原样回放须逐轮有独立资格记录，保留原 user/assistant；
实际合格数量不足时安排新样本补足，并在合并训练与验证后按规范歌词原句检查32次上限。
该模块不自动判断事实，也不代表已执行整批生成、人工风格确认或训练加载验证。
确认后可在课程配方设置 `reservations: confirmed-reservations.json`。该清单绑定
实际审核输入、人工确认和配额计划；`new_base` / `new_replay_gap` 分组只生成剩余槽位，
不会重写确认预览或原样回放。生成部分单独完成仍须合并审核、近重复检查和全量实际加载，
才能用于训练；缺少确认清单时会拒绝开始。
新构建还保存 `curriculum.sqlite` 的尝试、样本与输入记录，人工意见独立存放。
已完成构建会核验产物哈希；邻接来源上下文须匹配原文版本及实际位置。

新构建会按当前来源配置重新检查旧文档的域名、纳入/排除规则、正文质量、元数据类型及允许用途；
官方作品页可用于事实但不能自动当作本人日常风格，未核对说话人的自动字幕不能提供风格证据。
这些筛选保留历史原文与构建，不回写删除旧库。

通用 Python API 同时提供 `persona_metrics_v3` 的原文匹配、对话历史检查、盲评配对和成组 bootstrap，
以及 `ExperimentStore` 的 SQLite 实验记录导入与输入哈希核验。它们不包含本机训练脚本、自动评委后端
或 GPU 启动器；项目专属 `lab/` 脚本不属于这个包。指标与词面统计不能单独证明人物相似度。


事实评分持久化另提供 `ExperimentStore.import_fact_audit()` 和 `import_fact_review()`：保存事实槽位的分类结果、证据绑定与独立复核；完成记录不可覆盖，模型复核保留原始判断且不代表人工批准。事实评分不与人物语气评分合成一个“准确率”。具体实验报告和外部评委调度属于工作区脚本，不包含在此独立工具包中。


## 自由演唱评测命令

`benchmark` 将评测协议、原始回答和指标保存为独立版本，不启动训练或调用外部模型。
原创示例可以离线冻结；示例执行哈希仅为占位值，不能用于正式评分：

```bash
persona-data benchmark freeze --recipe configs/free-singing-demo.yaml --output workspace/demo-benchmark
persona-data benchmark status --workspace workspace/demo-benchmark
```

真实 YAML 使用同样字段，`character` 为人物 ID，`library` 可指向采集器的
`lyrics/library.json` 或包含完整 `full_text` 的歌曲目录，`cases` 是带 `id/system/users`
的评测 JSON，`reference_run` 为基准推理的 `run.json` 或待执行的完整参数元数据。
所有路径相对 YAML 解析。已有回答的分析必须选 `purpose: retrospective`；
`prospective` 会拒绝在协议冻结前开始的推理，不能补作“事先注册”的声明。

```bash
persona-data benchmark score --workspace workspace/benchmark --run /path/to/baseline-run
persona-data benchmark score --workspace workspace/benchmark --run /path/to/candidate-run
# SCORE_DIR 使用 score 命令返回的 output 路径：
persona-data benchmark compare --left BASELINE_SCORE_DIR --right CANDIDATE_SCORE_DIR --output workspace/comparison
```

推理目录须包含完成的 `run.json` 和 `responses.jsonl`，且记录文件哈希、生成条件与
实际系统提示词、对话历史；此命令不自行生成回答。必须使用各自先前生成的回复延续多轮，
不能用标准答案替换历史。冻结后的目录不可覆盖，评分可重复运行；结果与完整原始回答
保存在 `experiments.sqlite`，对比输出 `comparison.json/html`。

歌词逐字及文字有效率以全部回答为分母，文字匹配仅忽略 NFKC 后的标点和空白。
允许全库任意完整原句，拒绝改词、拼接、片段及多行唱词；共有歌词行不重复计算歌曲覆盖。
多样性与唱词真实性分别报告，事实、身份和自然度仍需独立审核，不自动推广候选模型。
旧评分 API 和报告保持原样。

多种子聊天可重复传 `--left` 和 `--right` 汇总；每个种子必须成对出现，同组不能混入
不同检查点。只允许种子变化，不能混合空/短提示词、不同题目、精度、解码规则或推理代码。
更新测试集后应冻结新协议，在同一新测试集上重新运行基准和候选；旧集合的分数单独保留。
这些检查核验推理记录与文件，不重新加载模型以核验运行时实现；应保留原推理执行记录。

## 针对性 SFT 与 DPO 数据

新增可选的混合监督数据准备、真实失败案例修复及 `preferences build/validate/export`。完整接口、监督边界与复现流程见 [SFT 与偏好数据](docs/sft-preferences.md)。`prepare-factory` 仅在现有训练环境中编码和检查数据，不启动训练。

## 角色生产版本

`persona-loom character-build` 使用已有资料导入、规划、生成、逐轮审核、发布及 Factory 接口。
生产配方的 `production` 字段固定事实覆盖、场景比例、主事实复用上限和首批通过门槛。
默认执行到 `ready`；`--until pilot` 停在新12段校准，`--until release` 停在完整数据、校准和本地归档。
`--resume` 只恢复缺失阶段，输入、源码或依赖变化必须换生产版本；失败候选及已封存产物不覆盖。

```bash
persona-loom character-build --workspace workspace/amiya-ep08-prod-v9-store \
  --config tool/configs/amiya-ep08-prod-v9.character.yaml \
  --recipe tool/configs/amiya-ep08-prod-v9.recipe.yaml \
  --teacher-config tool/configs/amiya-ep08.teacher.yaml \
  --authorization tool/configs/amiya-ep08-prod-v9.authorization.json \
  --evaluation-probes tool/configs/amiya-ep08.evaluation.yaml \
  --source-cache workspace/amiya-ep08-voice-v5 \
  --fact-review workspace/amiya-fact-curation-prod-v9/primary-agent-review.json \
  --factory-root ../llama-factory --model ../llm-training-assets/models/Qwen3.5-4B \
  --output workspace/amiya-ep08-prod-v9
```

代理审核必须绑定已有明确用户委托及本次配置、样本哈希。`import-character-samples` 和
`import-calibration` 支持 `--reviewer agent --authorization-id ID`，默认仍按历史人工回执处理。
代理判断不会写入人工字段，也不代替模型人工盲评。每条完整回复含“博士”是确定性要求；
明确陌生人不能被这样称呼，关系正确性另作审核。纯功能任务的中性表现不计作风格通过。
纯功能任务按实际对话目的判定，不以任务类别代替；例如记忆类的清点更新也可能只有功能性目标。
逐轮审核及代理准入均通过后才写入 accepted；拒绝候选保留，重试使用新候选 ID，并计入最多3次语义尝试。
代理回执与完整实际审核输入、全部回合判断、教师调用及版本交叉验证，不能只更换样本哈希复用回执。

`character-voice-preview --probes-only --probes FILE` 只生成新探针；
`--parents FILE` 从封存的 `records.jsonl` 扩写，文件逐项指定 `record_id`、`record_sha256`、
`turns`、`development`，继承原分区、证据和分组，从原开场重新生成所有后续回合。

`character-archive` 从合格发布包导出训练与审计两份本地 ZIP，附文件哈希。
`status --recipe FILE` 分别显示可规划、数据合格、可训练和模型已验证状态。
只有真实 `lf-tools data import → prepare → preflight` 全部通过才封存 `ready/receipt.json`。
预检仅做最长样本的一次隔离优化器步，不启动正式 SFT，不上传，不复用预检适配器。
已开始但未成功封存的 GPU 预检不会在恢复时自动再做一次优化器步；此时保留候选包并报告失败。
v1 在规划别名映射处失败；v2 的校准只通过10/12段且首次通过不足10，均保留为失败版本，不扩量。

生产v3最终10/12段合格、8段首次通过，未准入或扩量；全部候选与原审核结论在workspace/amiya-ep08-prod-v3-diagnostic保留。
v4将附带寒暄的功能任务按主要目标判定，仍单独报告中性任务；陌生人场景自然包含与博士持续相关的背景。
生产规划只接收同分区的已有用户目标、开场与发展，不接收旧回答、裁判意见或验证分区的用户计划。

生产校准记录：v4最终12段合格、9段首次通过，未达到10/12门槛，因此没有扩量；完整候选与原文见workspace/amiya-ep08-prod-v4-diagnostic。v5保留审核标准和事实分区，在结构化教师输出中先选择原文及本轮简短表达动作，再生成正文。此顺序只影响教师接口，不新增学生消息或训练字段；效果须通过新的12段校准验证。

v5最终11/12合格、10段首次通过；单轮陌生人记忆题三次用尽，版本未准入。隔离写法诊断在workspace/amiya-style-stress-v1，未向训练集准入任何记录。v6使用character-production/2：每个分区内交换记忆单轮槽位与其他类别的中短轮数，使记忆类至少2轮；精确轮数直方图、类别、场景、身份和边界标签配额不变。旧production/1仍保持原规则。审核与10/12首次通过门槛未变。


v6有3个槽位首次生成被拒绝，首次通过最高只能到9/12，因此提前停止后续调用；已保存5段合格对话及全部候选和中间状态，未扩量。诊断包为workspace/amiya-ep08-prod-v6-diagnostic。v7新增可选CharacterPack.delivery_strategy=source_choice_v1：单独选择有原文依据的简短说话方向，再由既有生成器写正文；纯功能任务不强制人物表演。准备内容只进入教师与审计记录，审核输入和学生消息不包含它。审核标准与配额不变，需通过全新12段校准后才能扩量。


v7的必需排程槽位用尽三次尝试，提前停止后保存2段合格对话（1段首次通过），原始结论见workspace/amiya-ep08-prod-v7-diagnostic。v8让生成与审核共用更明确的功能任务边界：任务所需的时间、容量和安全条件核对不自动算人物冲突；分享感受、小事、信任、歧视及互相关心仍按人物场景检查。neutral_task仍不计为人物风格通过。非knowledge类别的附带事实可供需要时使用，不强迫把日常交流改为剧情复盘；knowledge主要事实目标不变。旧批次不重判、不混入新批次，仍须全新12段达到10次首次通过和最终全部合格。


v8发现规划批次混合训练和验证原文，已经停止并整体隔离，记录在workspace/amiya-ep08-prod-v8-diagnostic。v9在选定本阶段槽位后按分区分别调用教师，普通批量入口同样修复；实际序列化教师输入和中断恢复均有回归测试。保留旧配置、证据分区和所有失败记录，旧批次12个开场加入排除表，v9仍从全新12段校准开始，不复用旧样本准入。
