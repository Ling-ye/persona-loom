# PersonaLoom · 织语

通过本地网页，把角色资料整理成可追溯的训练对话，再使用 **LLaMA-Factory** 训练角色 LoRA，
完成评测、聊天试用和可选的 Hugging Face 发布。用户输入角色、底座和参考来源，逐阶段审阅与确认。
默认学生输入没有角色卡、身份 system 或隐藏对话前缀。

当前支持 **Linux／WSL2、Python 3.12、本机 NVIDIA GPU**。教师接入 OpenAI 官方 Responses API，
检索模型与生成／审核模型分别配置。已在本机完成异世界情绪 + Qwen3.5-4B 的真实小规模闭环，
角色质量尚未达标；完整默认规模及其他待验收项见[验证范围](#验证范围与文档)。

## 当前架构

```mermaid
flowchart TD
    UI[Gradio 本地工作台] --> Service[Workbench 统一服务层]
    CLI[persona-loom workflow CLI] --> Service
    Service <--> State[(SQLite 任务、事件与阶段确认)]
    Service --> Worker[独立后台工作进程]
    Worker <--> State
    Worker --> Research[角色确认、资料检索与模型准备]
    Sources[用户链接、本地目录与上传文件] --> Research
    Research --> Evidence[冻结证据包与评测题]
    Evidence --> Data[persona_data 试样、扩量、独立审核与导出]
    Research -->|来源发现与证据整理| API[OpenAI Responses API]
    Data -->|生成与审核，关闭联网| API
    Data --> Prepare[lf_tools 编码、监督标签与真实训练步预检]
    subgraph GPU[独立训练环境 · GPU 锁串行执行]
        Factory[外部 LLaMA-Factory 原生 YAML 与 CLI]
        Inference[模型重载、行为推理与聊天]
        Factory -->|最低验证损失检查点| Inference
    end
    Prepare -->|LoRA 或 4-bit QLoRA| Factory
    Inference --> Eval[分项评测、原始回答与历史对比]
    Eval -->|语义评分| API
    Assets[(共享底座、历史 LoRA 与报告)] --> Research
    Assets -->|相同协议重跑历史模型| Inference
    Eval --> Package[LoRA 发布包与模型卡]
    Package -->|用户确认目标、版本与清单| HF[Hugging Face 版本分支]
    Service -->|输入变更| Revision[创建修订任务，校验并复用前序产物]
    Revision --> State
```

自有代码统一放在 `src/`。`persona_loom` 负责网页、编排和状态，`persona_data` 复用资料与数据流程，
`lf_tools` 复用编码审计、显存预检和评测工具。正式训练执行外部 `llamafactory-cli train`，使用原生 YAML。
应用在 `.venv-app` 中运行，训练和推理在 Factory 的 `.venv` 中运行。

任务由后台进程执行，关闭浏览器不会停止已启动的阶段。SQLite 保存状态、事件和确认记录，
确认绑定输入与产物指纹。同一 GPU 上的训练、评测推理和聊天共用锁，避免同时占用。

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
已有兼容 Factory 环境时，运行 `bash scripts/install.sh` 只安装应用，再在网页高级设置填写引擎和训练 Python 路径。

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
若 WSL 能访问而 Windows 不能，检查 WSL 与 Windows 的本机网络连通性和代理例外。

## 配置本地 API

首次启动会自动创建 `workspace/app/settings/api.local.json`。可以在“本地设置”保存凭证，
也可以直接编辑这个文件。网页和文件使用同一份配置，文件内容格式如下

```json
{
  "openai_api_key": "",
  "hf_token": ""
}
```

将 OpenAI Key 填入本地文件的 `openai_api_key`。`hf_token` 仅在发布时需要。
启动及运行下一阶段时优先读取本地文件，空字段回退到 `OPENAI_API_KEY`、`HF_TOKEN` 环境变量。
网页保存时，留空会保留已有值；已保存的密钥不会回填到网页。
如需清除本地凭证，在文件中将对应值改为空字符串，并同时检查环境变量。

API 模型名在“新建任务”中填写，凭证文件只保存上述两个字段。
检索模型需要支持 `web_search`，生成与审核模型需要支持结构化输出。
API 配置、运行目录和密钥均已排除在 Git 与模型发布包之外。

## 第一次训练

在“新建任务”填写目标角色、作品／所属世界、底座 HF ID 或 **Linux／WSL 内的模型路径**，
然后填写资料链接／目录，每行一个，也可以上传文件。首个已验证底座是 Qwen3.5-4B。
其他底座无法自动匹配时，需要在高级设置中指定兼容的 Factory 模板。

默认勾选联网补充，关闭后必须提供参考资料。默认先生成 12 段试样，再扩展到总计 200 段训练、
40 段验证；已接纳的试样计入训练总量。数量、检索限额和 API 预算可在高级设置修改。

创建后到“当前任务”，按下表推进。每个阶段分别点击 **“开始／恢复当前阶段”** 和 **“确认当前阶段”**，
确认后查看下一阶段，再手动开始。

| 阶段 | 查看与确认的内容 |
| --- | --- |
| 角色与检索计划 | 角色候选、作品、别名及检索范围；重名时先选择正确候选 |
| 资料与模型 | 下载或登记底座；审阅来源、原文证据、重复、冲突、知识边界和缺口 |
| 试样校准 | 完整试样对话、引用证据与独立审核结果 |
| 完整数据 | 训练／验证数量、覆盖情况、拒收原因和导出结果 |
| 训练预检 | 硬件、完整编码与监督标签、最长样本的真实训练步、最终原生 YAML |
| 训练 | 损失、检查点和按最低验证损失选出的模型 |
| 行为评测 | 训练前冻结的题目、实际回答、分项评分和历史同题对照 |
| 发布包 | LoRA、必要 tokenizer／模板、底座信息、配置摘要和模型卡 |
| 上传 | 在“发布 LoRA”生成目标预览，核对仓库、版本、可见性和清单，确认后启动上传 |

训练优先使用非量化 LoRA，资源不足时尝试 4-bit QLoRA。默认参数为 rank 8、alpha 16、
学习率 `5e-5`、2 epochs、有效 batch 8、seed 42，上下文上限 4096。
过长样本会阻止开训，不会静默截断或丢弃监督目标。

训练后在“聊天试用”体验选中的模型，点击“新会话”从空 system、无历史开始。
“执行完成”“自动质量门槛通过”“用户接受”分别记录，可以单独记录试用结论。
无需发布时，停在评测阶段即可。发布默认私有，每版使用独立 `release-版本` 分支，
上传后校验远端文件并保存 commit 回执。

### 修改任务与查看拒收

在“当前任务 → 修改输入并创建新版本”输入需要修改的字段 JSON，然后点击“创建修订任务”。
例如修改训练轮数

```json
{"epochs": 3}
```

工作台会自动选中新任务，展示已复用的阶段与下一步。原任务及其记录保留。

| 修改内容 | 最早重新执行的阶段 |
| --- | --- |
| 角色、生成／审核模型、联网开关或检索轮数／页面上限 | 角色与检索计划 |
| 参考来源、排除来源、底座／revision／模板 | 资料与模型 |
| 试样数量或随机种子 | 试样校准 |
| 训练／验证数量 | 完整数据；若同时改变有效试样数，则提前到试样阶段 |
| 训练轮数、上下文长度或训练环境 | 训练预检 |
| API 请求／token／输出上限 | 保留已完成产物，继续当前阶段；原待确认结果仍需确认 |

只有输入一致且产物指纹校验通过的前序阶段可以复用。新训练使用独立输出目录，
新的发布目标仍需单独确认。原任务中断时可使用“开始／恢复当前阶段”；训练状态不完整时需要新建运行重新训练。

“当前任务 → 来源与样本审阅”按训练／验证分区展示接纳数、候选拒收原因及次数，
并将审核回执校验失败单独统计。运行中、失败和旧任务均可查看已有记录。

## 资料与资产布局

本地资料支持 TXT、Markdown、PDF、JSONL、SRT、VTT。JSONL 必须是带来源与正文的资料记录，
训练用 `messages` 对话文件不能直接作为原文资料。搜索摘要只作线索，生成事实必须来自取得的原文。

来源按独立组划分训练／验证／测试，各分区都需要事实与明确归属的表达证据。
一个独立来源通常不足以开训；资料不足时会展示缺口。确认后冻结证据，后续生成与审核关闭联网。
角色资料只供教师使用，学生数据保留实际 user／assistant 对话。

| 路径 | 用途 |
| --- | --- |
| `src/persona_loom/` | 网页、CLI、任务服务、API 教师、检索、训练与发布编排 |
| `src/persona_data/` | 原有采集、证据库、多轮生成、审核、划分与导出 |
| `src/lf_tools/` | 原有编码审计、显存预检、模型登记与评测工具 |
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

`.gitignore` 排除运行目录、虚拟环境、密钥、本地配置、权重与训练状态，以及本机未发布的实验数据目录。
已登记的历史数据和必要测试样例仍保留版本控制。提交前可用 `python scripts/check_staged.py` 检查暂存区。

## 命令行使用

网页和 CLI 使用同一服务层。旧 `persona-data`、`persona-loom` 领域命令和 `lf-tools` 入口继续可用。
以下命令在 Linux／WSL 的项目根目录运行

```bash
.venv-app/bin/persona-loom workflow --help
.venv-app/bin/persona-loom workflow status
.venv-app/bin/persona-loom workflow history
.venv-app/bin/persona-loom workflow create run-spec.json
.venv-app/bin/persona-loom workflow resume RUN_ID
.venv-app/bin/persona-loom workflow status RUN_ID
.venv-app/bin/persona-loom workflow approve RUN_ID FINGERPRINT
.venv-app/bin/persona-loom workflow cancel RUN_ID
```

`run-spec.json` 遵循 [`RunSpec`](src/persona_loom/contracts.py)，不包含密钥。
`resume` 启动或恢复当前阶段，`approve` 的指纹取自 `status` 返回的当前阶段结果。

## 验证范围与文档

已验证离线资料→试样→扩量→审核→导出、阶段确认与恢复、修订复用、拒收统计、API 故障与发布版本保护。
在 RTX 5070 Ti 16GB 上完成了 Qwen3.5-4B 的真实 Factory SFT、重载、推理和历史模型对照。
2026-11-16 完成真实 OpenAI 生成的 2 段训练、2 段验证数据闭环，以及本轮与历史模型共 24 场语义评分。

这些结果证明小规模工程闭环可运行，**本轮角色质量未达标**。完整 12 段试样及 200/40 多轮扩量、
真实联网发现、实际 QLoRA 回退、新机器完整 CUDA 安装和真实 HF 上传仍需验收。
远程 GPU、Windows 原生训练、DPO 网页流程、旧 LoRA 续训和自动反复重训不在首版范围。

- [验证记录](docs/validation.md)与[真实小规模验证报告](docs/history/2026-11-15-real-smoke.md)
- [工作台运行协议](docs/workbench.md)与[迁移说明](docs/migration.md)
- [历史实验说明](docs/history/README-before-unification.md)、[旧 CLI 使用](tool/README.md)与[角色包](tool/docs/character-packs.md)

开发验证使用同一套测试入口，GPU、外部依赖与本地历史数据相关测试按可用条件执行

```bash
.venv-app/bin/python -m pip install -c environments/app.lock.txt -e ".[web,test,tracking]"
.venv-app/bin/python -m pytest -q
```

代码及引用部分的许可证与来源见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
