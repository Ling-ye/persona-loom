# PersonaLoom · 织语

用本地网页将角色资料整理为可追溯的多轮对话，通过 **LLaMA-Factory** 训练 LoRA，
再进行评测、聊天试用和 Hugging Face 发布。每个阶段展示产物，由用户确认后继续。
默认学生输入没有角色卡、身份 system 或隐藏对话前缀。

当前支持 Linux／WSL2、Python 3.12、本机 NVIDIA GPU。应用与训练使用两个虚拟环境。
教师使用 OpenAI Responses API，检索与生成模型分别配置。发布仅包含 LoRA。

## 安装与启动

推荐 Ubuntu 24.04 / WSL2；先安装 Python 3.12、venv、Git 和 NVIDIA 驱动。

    git clone https://github.com/Ling-ye/persona-loom.git
    cd persona-loom
    bash scripts/install.sh --training
    bash scripts/start.sh

打开 http://127.0.0.1:7860 。已有可用 Factory 环境时，只需运行
bash scripts/install.sh 安装网页，然后在高级设置填写训练环境路径。
安装程序固定 Factory 引擎提交 100e9a42c6c09f8f7849b70d60f3da445fb2024b，
并使用 environments 下的版本锁。不会将现有 Factory 仓库切换到别的提交；
已有引擎与固定版本不符时会停止并说明原因。

Windows 从 WSL 项目目录启动：

    powershell -File .\scripts\start-windows.ps1

首次安装可加 -Install。该脚本检查 WSL 并在 Linux 中安装／启动，Windows 不直接训练。
安装过程可能下载 CUDA 版 PyTorch 和底座依赖，请保留足够磁盘空间。

## 第一次训练

1. 在“本地设置”输入 OpenAI API Key，保存到本次服务内存。重启服务后需重新输入；
   也可通过 OPENAI_API_KEY 环境变量提供。不要把密钥写进配置文件。
2. 新建任务：填写角色、作品、底座 HF ID 或本地目录、可选资料目录／链接。
   分别填写可用的生成／审核模型和支持 web_search 的检索模型。
   默认勾选联网补充，关闭后必须提供资料。
3. 在“当前任务”启动角色确认，核对候选与检索范围，然后确认。
   资料阶段展示原文来源、证据跨度、重复、冲突和缺口。无法确认的资料会排除。
4. 核对默认 12 段试样及逐条审核，确认后扩展到合计 200 段训练、40 段验证。
   数量、检索限额和 API 预算都可修改。通过的试样计入训练总数。
5. 查看本机硬件、真实编码审计、GPU 训练步预检和原生 YAML，再确认开训。
   自动优先 LoRA，资源不足时尝试 4-bit QLoRA；过长样本不会静默截断。
6. 训练按验证损失选检查点。确认后执行冻结的行为评测，查看分项结果、原始回答
   和历史对照。在“聊天试用”体验空 system 的实际模型，可单独记录接受／不接受。
7. 准备发布包，在“发布 LoRA”填写 HF 仓库、版本和可见性（默认私有）。
   核对文件清单并确认后，才会实际上传。每版使用 release-版本 分支，保留远端 commit 回执。

每个阶段必须分别“开始”和“确认”。关闭网页不终止已启动的后台任务。
重新打开后可查看状态、取消或恢复；没有完整训练状态时需创建新运行重新训练。
修改已确认的输入会创建修订版本，保留原始运行和相同 API 请求缓存。

## 资料与质量边界

本地支持 TXT、Markdown、PDF、资料格式 JSONL、SRT、VTT。
训练对话格式 JSONL 不能作为原文资料。搜索摘要只作线索，不直接用于生成事实。
首版按独立来源组划分训练／验证／测试，需要各分区有事实与明确归属的表达证据；
资料不足会展示缺口，不能靠教师补写。

“执行完成”“自动质量门槛通过”“用户接受”分别记录。
工程测试通过不代表模型已经像目标角色，失败回答和诊断结论仍保留。
原有异世界情绪 v9、无身份提示预览和诊断版本保持各自原始结论，不自动升格为合格模型。

## 代码和资产

| 路径 | 内容 |
| --- | --- |
| src/persona_loom | 网页、任务服务、OpenAI 教师、检索、训练编排、发布 |
| src/persona_data | 原有采集、证据库、多轮生成、审核和导出 |
| src/lf_tools | 原有编码审计、显存预检、模型登记和评测 |
| presets | 角色预设、旧 Factory 配方与状态快照 |
| environments | 应用／训练依赖锁和引擎提交 |
| workspace/app | 本机运行数据库、缓存和阶段产物；不提交 |
| 同级 llm-training-assets | 共享底座、LoRA、历史报告；不搬动原件 |

可用 LLM_TRAINING_ASSETS 指定共享资产根、PERSONA_LOOM_HOME 指定任务根，
LLAMA_FACTORY_ROOT 指定引擎目录。旧 persona-data、persona-loom 领域命令和 lf-tools 入口保留。

    .venv-app/bin/persona-loom workflow --help
    .venv-app/bin/persona-loom workflow status
    .venv-app/bin/persona-loom workflow history
    .venv-app/bin/persona-loom workflow create run-spec.json
    .venv-app/bin/persona-loom workflow resume RUN_ID
    .venv-app/bin/persona-loom workflow approve RUN_ID FINGERPRINT
    .venv-app/bin/persona-loom workflow cancel RUN_ID

## 验证与文档

本机验证覆盖离线来源→试样→扩量→审核→导出、任务确认和恢复、API 故障、发布版本保护，
以及 Qwen3.5-4B 在 RTX 5070 Ti 上的真实 Factory SFT、重载、推理和历史模型对照。
真实 OpenAI API 全链路与真实 HF 上传仍需在网页配置凭证后完成，不能用离线测试代替。
详见 [验证记录](docs/validation.md)、[运行协议](docs/workbench.md) 和 [迁移说明](docs/migration.md)。

开发检查：

    .venv-app/bin/python -m pip install -c environments/app.lock.txt -e ".[test,tracking]"
    .venv-app/bin/python -m pytest -q

原有实验过程与验收状态保存在 [历史说明](docs/history/README-before-unification.md)；
原有 CLI 文档见 [tool/README.md](tool/README.md)、[角色包](tool/docs/character-packs.md)。
代码和引用部分的许可见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
