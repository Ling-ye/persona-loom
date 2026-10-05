# ヰ世界情緒 · Isekaijoucho

最新数据构建：`143bfe8953a06f927a882fbf`，更新日期：2026-10-05。

- [数据库](Isekaijoucho.sqlite)：138 份文档、247 个版本、503 条历史及当前证据；schema 2。
- [最新训练数据](exports/143bfe8953a06f927a882fbf/)：200 条对话，训练 160、验证 20、测试 20，共 397 次 assistant 回复。
- 每回合正文以“ヰヰ”自称、体现至少一处有公开来源支持的角色特征，结尾附 `\n♪ ` 与一行真实日语歌词；三项覆盖率均为 100%。
- [逐首覆盖与特征频次](exports/143bfe8953a06f927a882fbf/behavior_report.json)：38 首全部进入训练；歌词文本最多复用 5 次。
- [来源及逐回合注释](exports/143bfe8953a06f927a882fbf/provenance.json)、[公开资料覆盖](exports/143bfe8953a06f927a882fbf/coverage.json)、[数据检查](exports/143bfe8953a06f927a882fbf/validation.json)、[LLaMA-Factory 加载检查](exports/143bfe8953a06f927a882fbf/llamafactory_validation.json)。
- [全部对话审阅页](exports/143bfe8953a06f927a882fbf/review.html)、[6 条实际测试样例](exports/143bfe8953a06f927a882fbf/test_examples.md)、[训练后评测提示](exports/143bfe8953a06f927a882fbf/evaluation_prompts.jsonl)、[建议推理 system](exports/143bfe8953a06f927a882fbf/inference_system.txt)。
- [38 首完整歌词](songs/catalog.json)：`full_text` 保存完整正文；原件在 `lyrics/incoming/`。
- 历史 [普通风格构建](exports/5912ce003ed30d42b8056f1c/) 与 [200 条唱词构建](reviews/93162d94e197506450e99a19/) 保留，历史消息、原文、歌词均未改写。
- [发布摘要](release.json)、[全文件校验清单](snapshot.json)。

本实例选用 [专用配方](../../tool/configs/isekaijoucho-persona-singing.recipe.yaml)，通用配方仍可关闭角色强化和唱词。
“ヰヰ”来自用户指定规则；13 个特征记录本人原文、来源组、适用场景和中文表达参考。
单次表达仅作场景参考；至少两个独立来源组重复支持的表达才标为常用口癖。

歌词明确作为共享演唱素材；事实证据继续按来源组分区，风格特征仅从训练分区本人原话提炼。
验证、测试使用训练出现过的唱词和接唱组合，评估新对话情境，不能作为未见歌曲的泛化测试。
全部歌曲参与训练不表示完整歌词已被模型记住。推理时沿用相同 system，可结合 `songs/catalog.json` 检索需要的唱词。
本次交付是文本训练数据；尚未训练模型权重，实际行为保持率需训练后用评测提示测量。

新样本 `human_verified` 为 false；独立模型审核通过不表示真人说过合成内容。
工具代码适用仓库 MIT 许可证；公开原文、歌词与第三方内容的权利及使用条件以原始来源为准。本项目与角色本人及所属机构无隶属关系。
继续处理前用 `tool/scripts/restore_snapshot.py` 恢复至独立运行时目录。
