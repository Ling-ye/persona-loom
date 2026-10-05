# ヰ世界情緒 · Isekaijoucho

最新数据构建：`5912ce003ed30d42b8056f1c`，更新日期：2026-10-05。

- [数据库](Isekaijoucho.sqlite)：138 份文档、247 个版本、503 条历史及当前证据；schema 2。
- [最新训练数据](exports/5912ce003ed30d42b8056f1c/)：200 条中文公开表达风格对话，训练 160、验证 20、测试 20，共 397 次 assistant 回复。
- [来源与审核](exports/5912ce003ed30d42b8056f1c/provenance.json)、[覆盖报告](exports/5912ce003ed30d42b8056f1c/coverage.json)、[数据检查](exports/5912ce003ed30d42b8056f1c/validation.json)、[训练格式加载](exports/5912ce003ed30d42b8056f1c/llamafactory_validation.json)。
- [38 首完整歌词](songs/catalog.json)：`full_text` 是歌词正文；原件保存在 `lyrics/incoming/`。
- [历史 200 条唱词构建](reviews/93162d94e197506450e99a19/) 保留在库中，历史消息内容未重写。
- [发布摘要](release.json)、[全文件校验清单](snapshot.json)。

当前默认配方模拟本人公开表达风格，不强制添加唱词；唱词行为可选用独立配方。样本是合成对话，自动审核通过不表示真人说过这些内容，`human_verified` 为 false。事实和歌词来源按组隔离；共享风格画像只来自训练资料，验证/测试用于检查新情境。

工具代码适用仓库 MIT 许可证；公开原文、歌词和第三方内容的权利及使用条件以原始来源为准。本项目与角色本人及所属机构无隶属关系。

继续处理前使用 `tool/scripts/restore_snapshot.py` 恢复到独立运行时工作目录。发布目录不会用作可写运行时；恢复脚本会先核对哈希和数据库完整性。
