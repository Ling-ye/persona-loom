# PersonaLoom · 织语

从所选公开渠道或本地资料建立证据数据库，再生成可追溯的角色 SFT 数据集。独立 Python 工具，采用 CLI、YAML 配置、SQLite 和原文缓存。
默认忠于本人公开表达，输出语言和可选行为按人物/配方配置；项目主流程止于训练数据集，不启动训练或模型评测。

## 目录

| 目录 | 内容 |
| --- | --- |
| [`tool/`](tool/) | 源代码、渠道适配器目录、配置、测试和开发说明 |
| [`data/Isekaijoucho/`](data/Isekaijoucho/) | ヰ世界情緒资料库、原文、用户提供的歌词及当前 200 条数据集 |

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

## 当前数据

[当前样本目录](data/Isekaijoucho/reviews/93162d94e197506450e99a19/)包含 200 条对话：训练 160、验证 20、测试 20，其中 50 条为多轮，共 250 次 assistant 回复。每次回复末尾包含可追溯到本地原文的一句唱词。歌词原件共 38 首。

- [38 首歌曲与歌词原件](data/Isekaijoucho/songs/README.md)：[catalog.json](data/Isekaijoucho/songs/catalog.json) 的 `full_text` 包含完整歌词正文。
- [审阅页](data/Isekaijoucho/reviews/93162d94e197506450e99a19/review.html)：下载后在本地浏览器打开。
- [训练数据与 LLaMA-Factory 注册文件](data/Isekaijoucho/reviews/93162d94e197506450e99a19/dataset/)
- [数据审计](data/Isekaijoucho/reviews/93162d94e197506450e99a19/audit.json)与[来源追溯](data/Isekaijoucho/reviews/93162d94e197506450e99a19/provenance.json)

样本通过原文匹配、去重、来源分组、token 长度和当前 LLaMA-Factory 实际加载检查。前 100 条保留了原有确认结果；新增 100 条尚未标记为人工确认。尚未训练模型权重。

## 恢复数据库

可以直接用 SQLite 以只读方式查看 `data/Isekaijoucho/Isekaijoucho.sqlite`。需要通过 CLI 继续处理时，先恢复到工作目录：

```bash
python tool/scripts/restore_snapshot.py --destination tool/workspace/isekaijoucho-v5
persona-data status --workspace tool/workspace/isekaijoucho-v5
```

脚本会校验快照哈希和数据库完整性，将数据库恢复为运行时文件名 `corpus.sqlite`，并复制关联原文及资产。目标目录必须不存在或为空；已提交的 `Isekaijoucho.sqlite` 不会被修改。恢复后可使用 `tool/configs/isekaijoucho-v5.yaml`，生成前需调整其中的本机依赖路径。

## 当前边界

默认 build/run 已使用人物无关的配方流程，覆盖中文、日文、英文的离线测试；
新通用流程尚未重新调用真实生成后端产出生产数据。部分历史试样脚本仍针对该角色和固定的 100/200 条配方。公开网页、Wiki、字幕和本地导入已有实际成功记录；RSS 尚未完成真实渠道验证，X 公开适配器未取得成功帖文。X API、Bilibili、微博仍为计划项。

现有唱词样本保留在 `reviews/<build_id>/dataset/`。通用 `export` 现可兼容旧唱词构建并保持消息内容，
导出后可统一 `validate`。发布新数据用 `snapshot` 写入新目录，歌曲目录和正文由数据库派生。
历史构建保留在数据库，不等于当前训练集；机器审核不等于人工确认。

## 许可与数据来源

本仓库原有 [MIT 许可证](LICENSE)适用于工具代码及项目自有说明。`data/` 下采集原文、歌词和包含第三方内容的衍生样本不因此获得 MIT 授权，其权利与使用条件以原始来源为准；详见[数据说明](data/Isekaijoucho/README.md)。本项目与角色本人及所属机构无隶属关系。
