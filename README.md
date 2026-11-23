# PersonaLoom · 织语

PersonaLoom 是本地角色模型工作台。打开角色页签，选择底座、新资料或已审核数据集，逐步确认后由 LLaMA-Factory 训练 LoRA。每个模型版本可以单独续训、测评、聊天和导出。默认学生输入仅包含实际用户和助手消息。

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
    Parent[同底座父 LoRA] -->|可选续训| Train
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

## 设计训练数据集

角色页的「出题设计与待补语料」显示各分区的来源、可出的题型及补料要求。资料阶段冻结设计，试样阶段可查看每道题考察的能力、独立审题结果和实际回答。历史任务可点「查看出题设计与补料清单」做只读预览。还没有任务时，同一个按钮会列出该角色起步所需的原文。命令行使用 `persona-loom workflow design <任务ID>`，加 `--json` 可查看完整设计。尚未创建任务时可用 `persona-loom workflow design --role amiya` 单独查看补料清单。

调研依据、两位角色的出题示例与补料建议见[角色数据集设计](docs/dataset-design.md)。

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

联网补充使用独立的 OpenAI 检索模型。要使用该功能或选择 OpenAI API 教师，在本地设置中保存 API Key，或编辑 `workspace/app/settings/api.local.json`。网页重新启动时优先读取该文件，空值回退至环境变量。HF 凭证只在选择发布时需要。

```json
{"openai_api_key": "", "hf_token": ""}
```

新训练默认使用共享资产目录下的 `models/Qwen3.5-9B`。在角色页签可以选择其他底座，也可在 `workspace/app/settings/training.local.json` 设置本机默认目录。

```json
{"model": "/absolute/path/to/Qwen3.5-9B"}
```

## 第一次训练

1. 打开对应角色页签，在「版本与试聊」选择底座。在「设置 → 角色与历史资产」可以登记新角色。
2. 进入「任务 → 从底座新建训练」。训练底座默认沿用当前选择，可以填写其他 HF ID 或本地模型目录。选择已审核数据集，或从参考资料生成。可以填写本地路径、链接或选用角色资料包。阿米娅的第 8 章范围和默认对话对象「博士」来自角色包。
3. 点击「创建任务」，在每个确认点审阅阶段产物。「试样逐题审阅」展示题目、回答和审核依据，更多信息在「任务详情与高级操作」。默认生成 12 段试样，再达到总计 200 段训练和 40 段验证。导入已审核数据集会沿用其计数。
4. 核对目标底座的重新编码、监督标签、显存预检和原生 YAML。默认 rank 8、alpha 16、学习率 `5e-5`、2 epochs、有效 batch 8，优先使用 LoRA，显存不足时尝试 4-bit QLoRA。确认开训后按最低验证损失选取检查点并重载。
5. 确认训练产物后，版本进入该角色和底座的索引。评测和试用分别记录自动判定与用户结论。资源包确认后可在本机结束。如果需要上传，先生成包含 HF 目标、版本和可见性的预览，再确认上传。

## 续训、测评和使用已有模型

- **续训**　在版本树点选任意可用节点，点击「续训」并确认数据。非分支头自动产生新分支。Factory 加载父 LoRA，使用新优化器和独立输出目录。有竞争更新时，各模型版本仍可在树上选择。
- **恢复中断**　打开原任务并点击「开始或恢复」。训练恢复会检查优化器、调度器、trainer state 和随机状态。
- **本机试聊**　点选版本后点击「启动试聊」，就绪后可在同一模型进程连续对话。「切换并启动」加载另一个版本，「停止试聊」释放显卡。聊天记录按版本保存。
- **模型详情与操作**　展开后可测评所选版本、查报告、设为常用版本或导出本地 LoRA。独立测评使用冻结题集，可指定同角色同底座的对照版本。重复或已曝光的题目按回归测评记录。
- **修订任务**　使用当前角色的修订表单修改参数，例如 `{"epochs": 3}`。后台校验并复用不受变更影响的阶段；模型分支和任务修订各自独立。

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
