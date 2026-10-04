# PersonaLoom 工具（persona-data）

从用户选择的公开渠道采集角色资料，建立本地证据库，生成可追溯的中文 SFT 对话。
独立 Python 包，不依赖 LLaMA-Factory 才能采集；训练格式导出和加载验证是可选集成。

## 安装与运行

Python 3.11+，推荐 WSL/Linux。下面在本目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
persona-data channels list
persona-data channels inspect youtube
persona-data check --config configs/isekaijoucho.yaml --teacher
persona-data collect --config configs/isekaijoucho.yaml
persona-data build --config configs/isekaijoucho.yaml --target 100
persona-data build --config configs/isekaijoucho.yaml --target 1000
persona-data status --config configs/isekaijoucho.yaml
```

首次生成 >100 条会先执行100条试验，验证通过再继续。所有阶段保留来源和检查点；
重复 build 使用相同来源快照与生成设置时会继续已有样本。不要同时对同一角色运行两个 build。
通过100条试验后，parallel_batches 可设置1至4个批次并行处理（默认1）；数据库写入与全局去重仍依次完成，失败时保留已经合格的结果。
每批请求先持久化，恢复时重用原批次及缓存。审核编号缺失或重复时最多修复三轮，已经给出的内容拒绝结论不会通过重试变成通过。
collect 支持 --channels web,mediawiki 和 --no-search；build 支持同样的渠道筛选。
CLI 的渠道参数只能缩小已启用集合，不能偷偷开启配置中禁用的来源。

模型使用 Codex CLI/ChatGPT 账号，计算发生在云端。当前用户实例已验证
GPT-5.6-Sol/xhigh 配合 Codex CLI 0.160.0。旧 CLI 0.142.5 无法调用该模型。
配置可设置任意已经验证可用的模型；工具不会自动切换模型或使用付费 API。

Windows/WSL 环境可调用已登录的 Windows codex.exe。本实例的隔离 CLI 位于
workspace/runtime；scripts/install_project_codex.py 下载固定官方版本并校验 SHA256，
不覆盖全局安装。其他用户修改 generation.command 即可使用自己的 CLI。
tokenizer_path 指向本地模型目录，validation_python 指向安装了 Transformers/LLaMA-Factory 的 Python。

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
- exports/<build_id>：train/validation/test.jsonl、dataset_info.json、provenance.json、
  manifest.json、coverage.json、review_sample.json、llamafactory.yaml。
- llamafactory_validation.json：实际 LF 加载、模板编码、标签掩码和无截断检查的结果。

关闭来源后，旧资料仍保留，但新的构建不会使用它。导出旧构建时如果来源配置已经变化，
工具会拒绝并要求重新 build。每个构建固定资料版本，新增资料会形成新的构建ID。
文档重复、转载和同一采访的分页先分组，再划分集合；风格画像只使用训练来源。

生成内容是合成对话，机器审核不代表人工确认。证据不足或质量不达标时导出实际数量及缺口，
不将大量重复改写充数。日常运行数据默认留在被忽略的 workspace。当前选定的数据快照单独放在仓库 data/Isekaijoucho，
与本目录的工具代码分开维护。工具代码沿用仓库根目录的 MIT 许可证；第三方内容不适用该授权。

## 新版正文审阅试样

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


## 当前 200 条唱词快照

仓库 `data/Isekaijoucho/` 保存当前数据库和 200 条数据集。先按根目录 README 恢复快照，
再运行 `persona-data status --config configs/isekaijoucho-v5.yaml`。
`configs/isekaijoucho-expand-v5.yaml` 是从已确认 100 条扩展至 200 条的配方，
不会继续扩大至 1,000 条。前述 v3/v4 命令属于历史阶段。

唱词构建使用专用流程，其结果在 `reviews/<build_id>/dataset/`。
当前通用 `export` / `validate` 命令仍面向 `build` 的通用样本结构，不适用于唱词构建。
历史审计脚本还引用原本机的前一版工作区；快照可独立读取和校验，但不包含旧工作区整套副本、
teacher 缓存、CLI 二进制、模型权重或账号凭据。
