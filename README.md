# PersonaLoom · 织语

PersonaLoom 是本地角色模型工作台。打开角色页签，选择底座、新资料或已审核数据集，逐步确认后由 LLaMA-Factory 训练 LoRA。每个模型版本可以单独继续训练、测评、聊天和导出。默认学生输入仅包含实际用户和助手消息。

## 当前架构

```mermaid
flowchart TD
    UI[Gradio 角色页签] --> Service[Workbench]
    CLI[Codex 或命令行] --> Service
    Service <--> Index[(SQLite 任务、确认、角色与模型索引)]
    Service --> Input[信息配置输入层]
    Input --> Data[数据库生成层]
    Pack[通用资料或角色包] --> Data
    Data -->|整理、生成、独立审核| Teacher[Codex CLI 或 OpenAI API]
    Reviewed[已审核数据集版本] -->|显式选用| Data
    Data -->|分区对话和冻结题集| Train[后训练层 · LLaMA-Factory]
    Parent[同底座父 LoRA] -->|可选继续训练| Train
    Train -->|重载和用户确认| Version[角色 → 底座指纹 → 分支 → 版本]
    Version --> Eval[测评层 · 实际回答与同协议对照]
    Version --> Chat[空 system 聊天]
    Eval --> Output[最终结论和资源输出层]
    Version --> Output
    Output --> Local[本地 LoRA 包与模型卡]
    Output -->|单独确认| Hub[Hugging Face]
```

| 对外接口 | 内部阶段 | 可复用产物 |
| --- | --- | --- |
| 信息配置输入 | `identify` | 任务配置、角色候选、资料范围、底座和预算 |
| 数据库生成 | `research`、`pilot`、`dataset` | 证据跨度、来源分区、冻结题、审核回执、试样、带指纹的数据集及两份分区 JSONL |
| 后训练 | `prepare`、`train` | 原生 YAML、监督标签检查、最长样本真实训练步、验证损失、重载后的 LoRA |
| 测评 | `evaluate` | 开发／留出逐题回答、失败引文、语义评分及同协议对照 |
| 最终结论和资源输出 | `package`、`publish` | 执行结果、质量判定、用户试用结论、加载说明和文件清单 |

Gradio 和 CLI 共用服务与 SQLite 工作区。长任务在后台子进程运行，窗口关闭后可重新进入同一确认点。证据、数据和开训确认继续绑定既有阶段 ID 与产物指纹。GPU 锁协调训练和推理。

## 正式训练集

已指定正式训练集的角色，从底座训练和从旧模型续训都默认读取同一版。训练默认一轮，每个监督目标读取一次。扩充时默认从正式版开始，保存的新版本供审核，暂不替换正式版。其他角色沿用原来的选择方式。

本机灰泽满使用 **V10**，包含 288 段日常核心对话和 12 段带背景的对话。两组各读一次，共 300 段、321 个回答目标。26 段为多轮，历史仅供理解，只有指定的回答计入损失。后续扩充以 `workspace/hazel-official/current.json` 中的正式版本为起点。

- 用 `persona-loom roles datasets <角色ID>` 查看当前可见版本。加 `--include-archived` 可查看 V9 和历史版本。
- 默认训练和继续训练使用同一份正式快照。V9 已包含在 V10 中，不要再叠加读取。旧版本按编号归档，原文件和模型来源保留。
- [查看 V10 的数据变化、审核范围和验收结果](docs/hazel-v10.md)。

<details>
<summary>从本机已启用的 V9 升级到 V10</summary>

仅支持从已安装且设为正式版的 V9 升级。仓库只提供代码、测试和说明。须在本机保留工作台数据库、V9 快照、封存的 V9 和 V10 目录及关联录播转写和历史分区核验文件。

在已安装 PersonaLoom 的环境中，先运行 `python scripts/upgrade_hazel_v10.py workspace`。默认只验证临时副本。缺少正式 V9、封存内容变化、历史目标或评测分区不一致时会拒绝升级。

加 `--activate` 才会备份索引、登记 V10、归档 V9，并更新本机版本清单。已启用 V10 时可重复核验。整个过程不创建训练任务。

复核分词时，使用 `persona-loom roles checkout-dataset <角色ID> <版本ID> <本机新目录>` 导出快照。在安装 LLaMA-Factory 的环境中运行 `PYTHONPATH=src python scripts/check_hazel_v9_tokens.py workspace <本机新目录>/records.jsonl <本机原分词器目录> --version v10`。核验历史 V9 时用 `--version v9`。原始记录、逐条审核、导出目录和模型权重均留在本机。

</details>

## 设计训练数据集

角色页的「出题设计与待补语料」显示各分区的来源、可出的题型及补料要求。资料阶段冻结设计，试样阶段可查看每道题考察的能力、独立审题结果和实际回答。历史任务可点「查看出题设计与补料清单」做只读预览。还没有任务时，同一个按钮会列出该角色起步所需的原文。命令行使用 `persona-loom workflow design <任务ID>`，加 `--json` 可查看完整设计。尚未创建任务时可用 `persona-loom workflow design --role amiya` 单独查看补料清单。

调研依据、两位角色的出题示例与补料建议见[角色数据集设计](docs/dataset-design.md)。
直播切片的采集、入库、原答配对及监督覆盖核对见[录音对话数据集](docs/recording-datasets.md)。

## 安装与启动

推荐 Ubuntu 24.04 或其 WSL2 发行版。先准备 Python 3.12、`venv`、Git 和可用的 NVIDIA 驱动，
在 Linux／WSL 内确认 `nvidia-smi` 可以识别显卡，然后运行

```bash
git clone https://github.com/Ling-ye/persona-loom.git
cd persona-loom
bash scripts/install.sh --training
bash scripts/start.sh
```

打开 [本地工作台](http://127.0.0.1:7860)。更换端口可用 `bash scripts/start.sh --port 7861`。
已有兼容 Factory 环境时，运行 `bash scripts/install.sh` 只安装应用，再通过任务 JSON 的 `factory_root` 和 `training_python` 指定路径。

安装脚本使用 [`environments/`](environments) 中的依赖锁，固定 Factory 引擎提交
`100e9a42c6c09f8f7849b70d60f3da445fb2024b`。已有引擎会进行源码一致性检查，不会自动切换其提交。
首次安装可能下载 CUDA 版 PyTorch，底座模型也需要独立的磁盘空间。

Windows 可在 WSL 项目的 PowerShell 目录中运行

```powershell
powershell -File .\scripts\start-windows.ps1
# 首次安装应用及训练环境
powershell -File .\scripts\start-windows.ps1 -Install
```

脚本在 WSL 内执行安装与启动。网页目前只绑定本机地址，Windows 原生训练不在首版范围。
如果 Windows 打不开页面，先在 WSL 中运行 `curl --noproxy '*' http://127.0.0.1:7860/`。
若 WSL 能访问而 Windows 回环连接超时，已安装 Windows Node.js 的机器可运行 `powershell -File .\scripts\start-windows.ps1 -Bridge`。此模式只监听 Windows 回环地址，将连接送至 WSL 内部端口。


## 教师与底座配置

新任务默认使用已登录的 Codex CLI。运行 `codex login status` 检查账户。本地资料模式可以关闭联网补充，这时资料整理、生成、独立审核及语义评分均使用 Codex 登录。WSL 可使用原生 CLI 或已登录的 Windows `codex.exe`，也可通过 `PERSONA_LOOM_CODEX_COMMAND` 指定可执行文件。仓库技能随请求写入版本指纹。已有任务按创建时的教师恢复。

在「数据集构建 → 构建选项」可选择教师后端、生成与审核模型和检索模型。勾选一条 AI 搜索指引后，采集任务会按指引调用独立的 OpenAI 联网检索。测评页的「评分配置」单独选择评审模型。后台会在相关任务启动时读取 `workspace/app/settings/api.local.json`，空值回退到 `OPENAI_API_KEY` 和 `HF_TOKEN` 环境变量。

```json
{"openai_api_key": "", "hf_token": ""}
```

新训练默认使用共享资产目录下的 `models/Qwen3.5-9B`。在角色页签可以选择其他底座，也可在 `workspace/app/settings/training.local.json` 设置本机默认目录。

```json
{"model": "/absolute/path/to/Qwen3.5-9B"}
```

## 使用角色工作台

打开 [本机工作台](http://127.0.0.1:7860/)，选择角色或点「＋ 新增角色」。每个角色有三个页面，刷新后会恢复上次打开的页面和所选模型版本。

| 页面 | 操作 | 产物 |
| --- | --- | --- |
| 数据集构建 | 勾选参考来源，选择父版本或「从零构建」，点「开始构建」。工作台按配置补查原文、独立审核新对话并合并 | 默认新增 200 段训练和 40 段验证对话。后台首批 12 段计入训练目标 |
| 后训练 | 从已审核数据集点「用于后训练」，选择底座。继续训练时在版本树选择父节点。点「开始预检」，核对显存、标签和原生 YAML 后点「确认开训」 | 训练／验证损失、已重载的最佳 LoRA 检查点、带父节点的模型版本 |
| 测评 | 选择模型、冻结题集版本和分区，点「开始测评」。点击结果查看实际回答与评分依据，点击变化曲线的数据点可打开原始报告 | 单次报告、同题集跨版本曲线、同版本历次测评曲线 |

构建完成后，在「数据集版本」按分区浏览和展开整段对话。可以修改任一轮、标记删除或撤销，再点「保存为新版本」。保存前的草稿会在当前浏览器页签内保留。旧版本及关联训练记录可继续查看。预算或尝试次数用尽时，报告会列出已接纳数量和缺口；有新增对话且训练、验证分区均有效时会保存部分完成的版本。

需要训练时点「用于后训练」。后训练任务在模型登记后结束。需要测评时，从训练记录点「去测评」。阿米娅的冻结资料包沿用主线第 8 章和默认对话对象「博士」。

自定义测评集可在「测评 → 导入题集」下载 JSONL 模板。每行一道题，`users` 数组依次给出单轮或多轮用户发言。预览时会标明错误行，确认后得到题集版本。知识题需要选择评分证据并提供有效的 `evidence_ids`。

「手动试聊」位于测评页，点「启动试聊」加载当前选中模型。多轮聊天复用同一进程，按角色和版本保存记录。预检、训练或评测需要显卡时，可以在这里停止试聊释放显存。

原任务可在当前阶段所属页面继续确认或恢复。通过 `persona-loom models export` 可以导出本地 LoRA。独立的 HF 发布仍需选择仓库、版本并确认上传。

## 资料与资产布局

本地资料支持 TXT、Markdown、PDF、JSONL、SRT、VTT。JSONL 必须是带来源与正文的资料记录，
训练用 `messages` 对话文件不能直接作为原文资料。搜索摘要只作线索，生成事实必须来自取得的原文。

来源按独立组划分训练／验证／测试，各分区都需要事实与明确归属的表达证据。
一个独立来源通常不足以开训；资料不足时会展示缺口。确认后冻结证据，后续生成与审核关闭联网。
角色资料只供教师使用，学生数据保留实际 user／assistant 对话。

| 路径 | 用途 |
| --- | --- |
| `src/persona_loom/` | 网页、CLI、任务服务、Codex／OpenAI 教师、检索、训练与发布编排 |
| `src/persona_data/` | 原有采集、证据库、多轮生成、审核、划分与导出 |
| `src/lf_tools/` | 原有编码审计、显存预检、模型登记与评测工具 |
| `.agents/skills/` | 资料整理、对话生成和独立审核的 Codex 技能 |
| `presets/` | 角色预设、历史 Factory 配方与状态快照 |
| `environments/` | 应用与训练依赖锁、Factory 引擎版本 |
| `tests/`、`tool/tests/` | 整合层与原有流程的回归测试 |
| `tool/`、`data/`、`docs/history/` | 兼容入口、已登记的历史数据与实验文档 |
| `workspace/app/` | 本机配置、SQLite、API 缓存和阶段产物，不提交 |
| 同级 `llama-factory/` | 外部训练引擎及其 GPU 虚拟环境 |
| 同级 `llm-training-assets/` | 共享底座、LoRA、历史报告，保留原件 |

可通过 `PERSONA_LOOM_HOME` 指定任务根、`LLM_TRAINING_ASSETS` 指定共享资产根、
`LLAMA_FACTORY_ROOT` 指定引擎目录。修改任务根后，凭证文件随之位于新根的 `settings/api.local.json`。
旧路径通过兼容解析访问，异世界情绪 v9、无身份提示预览和诊断版本保留各自原始验收结论。

已有模型在对应角色的版本树中查看。历史评测可用 `persona-loom models assessments` 查询，已审核数据集在创建训练任务时选择。默认工作区首次初始化会登记可识别的历史资产。迁移资产后可用 `persona-loom roles import-history` 补充登记。

`.gitignore` 排除运行目录、虚拟环境、密钥、本地配置、权重与训练状态，以及本机未发布的实验数据目录。
已登记的历史数据和必要测试样例仍保留版本控制。提交前可用 `python scripts/check_staged.py` 检查暂存区。


## 命令行使用

在 Linux／WSL 项目根目录运行。Codex 可以直接调用这些入口并把待确认的指纹交给用户。工作台会显示同一任务。

```bash
source .venv-app/bin/activate
persona-loom roles import-history
persona-loom roles list
persona-loom roles datasets amiya
persona-loom models list isekaijoucho
persona-loom workflow create run-spec.json --start
persona-loom workflow status RUN_ID
persona-loom workflow approve RUN_ID FINGERPRINT --advance
persona-loom workflow resume RUN_ID
persona-loom models continue amiya VERSION_ID DATASET_ID --branch test-r1
persona-loom models evaluate amiya VERSION_ID DATASET_ID
persona-loom models assessments amiya VERSION_ID
persona-loom models export amiya VERSION_ID
```

本地生成任务示例，路径应指向实际原文资料。其余选项见 [RunSpec](src/persona_loom/contracts.py)。

```json
{
  "role_id": "isekaijoucho",
  "character": "异世界情绪",
  "teacher_backend": "codex",
  "supplement_web": false,
  "sources": ["/absolute/path/to/interviews"]
}
```

## 验证与历史

本机已验证小规模 Codex 数据生成和审核、9B 重新编码与 QLoRA、从 4B 父 LoRA 续训、重载和同题独立评测。小规模验收用于验证执行路径。角色效果以所选版本的实际报告与试用记录为准。阿米娅 v14-r6 保留「训练完成、评测由用户停止」的历史结论。

- [五层工作台验收记录](docs/history/2026-11-18-role-workbench.md)
- [原有 4B 训练实测](docs/history/2026-11-15-real-smoke.md)
- [历史迁移说明](docs/migration.md)、[角色包](tool/docs/character-packs.md)及[原有 CLI](tool/README.md)

```bash
.venv-app/bin/python -m pip install -c environments/app.lock.txt -e ".[web,test,tracking]"
.venv-app/bin/python -m pytest -q
```

代码及引用部分的许可证与来源见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
