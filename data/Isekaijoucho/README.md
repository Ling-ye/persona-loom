# ヰ世界情緒 · Isekaijoucho

最新构建：f24fcb33ecf7896c4982bac4，更新日期：2026-10-07。

- [最新训练数据](exports/f24fcb33ecf7896c4982bac4/)：500条对话，训练400、验证50、测试50，共997次assistant回复。
- 新增300条，分区240／30／30；单轮、双轮、三轮各100条，共600次回复。主题为日常180、人物事实75、不确定性45。
- 原200条完整继承，正文、system消息、分区、来源和审核保持原样。[继承审计](exports/f24fcb33ecf7896c4982bac4/retention_audit.json)。
- 新增每回合以ヰヰ自称，至少体现两种有公开依据的角色表达特征，其中一处为辨识度明确的措辞或反应，并附一行真实日语唱词；覆盖率均为100%。
- [角色特征频次表](exports/f24fcb33ecf7896c4982bac4/persona_feature_report.md)、[行为及逐首覆盖报告](exports/f24fcb33ecf7896c4982bac4/behavior_report.json)：新增普通情境210、点歌60、接唱30；38首歌曲全部在合并训练集中覆盖，歌词每行跨500条最多使用5次。
- [6条实际新增测试对话](exports/f24fcb33ecf7896c4982bac4/test_examples.md)、[全部对话审阅](exports/f24fcb33ecf7896c4982bac4/review.html)、[逐回合来源](exports/f24fcb33ecf7896c4982bac4/provenance.json)、[数据验收](exports/f24fcb33ecf7896c4982bac4/validation.json)、[LLaMA-Factory验收](exports/f24fcb33ecf7896c4982bac4/llamafactory_validation.json)。
- [建议推理system](exports/f24fcb33ecf7896c4982bac4/inference_system.txt)、[训练后评测提示](exports/f24fcb33ecf7896c4982bac4/evaluation_prompts.jsonl)、[训练配置](exports/f24fcb33ecf7896c4982bac4/llamafactory.yaml)。
- train/validation/test.jsonl为合并500条；additional_train/additional_validation/additional_test.jsonl为新增300条。训练时选择一组，避免同时加载而重复训练。
- [38首完整歌词](songs/catalog.json)保存完整正文；原件在lyrics/incoming/，公开资料原件在raw/。
- 历史构建与导出保留，包括[原200条角色唱歌数据](exports/143bfe8953a06f927a882fbf/)、[普通风格构建](exports/5912ce003ed30d42b8056f1c/)和[历史唱词审核](reviews/93162d94e197506450e99a19/)。
- 大型生成缓存采用无损压缩；全部历史任务逐条比对一致，旧格式读取保持兼容。
- [数据库](Isekaijoucho.sqlite)、[发布摘要](release.json)、[完整快照校验清单](snapshot.json)。

本次采用[强角色增量配方](../../tool/configs/isekaijoucho-persona-strong-expansion.recipe.yaml)。允许高频、鲜明、刻意地放大本人公开表达；原特征频次标签保持不变，高频使用标注为训练强化。ヰヰ来自用户指定规则，新情境反应为公开表达风格的模拟，未新增私人经历或自定义口头禅。

事实继续按来源组分区，风格特征来自训练分区本人原话。歌词作为明确共享的演唱素材；验证和测试使用合并训练集已见唱词及接唱组合，评估新的交流情境。全部歌曲参与训练不表示模型记住完整歌词。

本次交付文本数据库和数据集，未训练模型权重。human_verified为false，自动审核通过不表示本人说过合成内容。工具代码采用 [MITNC-1.0](../../LICENSE) 许可证；公开原文、歌词及第三方内容的权利和使用条件以原始来源为准，本项目与角色本人及所属机构无隶属关系。
继续处理前用tool/scripts/restore_snapshot.py恢复至独立运行区。
