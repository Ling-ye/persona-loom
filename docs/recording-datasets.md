# 从直播切片建立可核验的对话数据集

直播里最值得保留的是「谁在什么情况下说了哪一句」。同一句答复配五个拟写问题能提供问法变化，但录音覆盖仍只有一段。资料库保留每个来源与审核记录，训练数据集按实际监督到的轮次计算覆盖。

## 采集与核验

安装项目媒体扩展 `pip install -e '.[media,media-ocr]'`，准备本地转写模型与词表。从仓库环境运行以下命令，示例中的变量指向实际的本地路径、角色名和工作台 ID。

```sh
persona-loom media collect "$VIDEO" "$CLIP_DIR" "$SPEAKER" "$ASR_MODEL" "$ASR_TOKENS"
persona-loom media review-schema
persona-loom media verify "$CLIP_DIR" "$REVIEW_JSON" --role "$ROLE_ID"
```

视频链接保留 B 站分 P，本地录播保留地址和文件指纹。OCR 默认取底部字幕带，同时遮住左上观众区。对于其他排版可调整 `--region`。结合原音、时码、说话人依据复核候选；静音叠字、剪辑标题、未经确认的旁人台词不得记作主播原答。需要核对主播读弹幕时，用 `--cross-model` 和 `--cross-tokens` 提供独立转写。限速可用环境变量 `PERSONA_LOOM_DOWNLOAD_BPS` 按字节每秒配置。

审核时分别标记屏上可确认的原弹幕、主播读出的内容、仅知现场背景三类来话。底部字幕能支持主播的回复，不能单凭回复反推谁提了什么问题。同一视频可提交多个已核验的时间窗。音轨、场次和资料分区一起核对，同场或同音轨不能横跨训练、验证和测试。

## 从观众来话建立训练和测试集

先给原场直播定分区。完整回放、重传和同场不同切片使用同一个 `event`。观众可以随时起新话题、开玩笑或随口发问。核验时记录观众具体说了什么，以及主播哪句话接住了它。审核者标明来话来源和回答对象，观众的提问动机可以未知。

1. **看消息所在的位置。** 播放回应前后的完整片段。普通聊天框、棉花糖卡、付费留言卡和剪辑字幕可能同时出现。用下列命令查看指定时刻；`--region` 支持只取消息正文，避免保留昵称。
2. **判断回应对象。** 找主播念出的词、回答的对象或纠正的预设，再回看相邻消息。主播可能先谢礼、喝水、回答别人，再接回原问题。只听到主播时，用两套转写核对读句，还须从上下文分清她是在读消息、反问自己，还是转述他人。
3. **把结论写入核验文件。** 每个 `exchange` 可以加 `audience`。填入渠道、来意、归因依据和能观察到的合格接法。屏上读得到的原文沿用既有枚举 `screen_chat`，必须记录原文帧时刻和位置。只有读句就用 `host_readback`。渠道看不出来就填 `unknown`。
4. **一起导出所有分区。** 训练用完整可核实来话和主播原答。验证和测试只把观众消息交给模型，评分者按样本 ID 查看本机审核记录里的参考原答和标准。训练前冻结测试文件；按渠道和直播场次报告结果。

```sh
persona-loom media audience-frame "$CLIP_DIR" 12.5 --region 0.2,0.2,0.7,0.7
persona-loom media review-schema
persona-loom media verify "$CLIP_DIR" "$REVIEW_JSON"
persona-loom media audience-build "$ROLE_ID" "$PARENT_DATASET_ID" "$NEW_OUTPUT" "$TRAIN_MANIFEST" "$TEST_MANIFEST"
```

本轮抽样的数量、跨切片污染实例和同条件对照方案见[灰泽满 v32 复盘](history/2026-12-09-audience-cues.md)。

<details>
<summary>核验字段与导出文件</summary>

下面是一条虚构的字段示例。实际记录应写出能回放的证据。

```json
"audience": {
  "decision": "confirmed",
  "channel": "marshmallow",
  "intent": "想知道主播在两本书之间会怎样选。",
  "basis": "中央投稿卡同时列出两本书。主播念出两本书名并说明自己的选择，左侧弹幕在讨论背景音乐。",
  "criterion": "对给出的两本书作出选择，给出与提问有关的理由。",
  "frame_seconds": 12.5,
  "region": [0.2, 0.2, 0.7, 0.7]
}
```

渠道可选 `danmaku`、`marshmallow`、`sc`、`unknown`。归属明确填 `confirmed`。只有合理猜测填 `inferred`，在 `intent` 和 `basis` 中写出可能来意和歧义。独白、自问或节目对白填 `not_audience`。保留旧清单时，无归因字段的条目在这个导出中记为 `unreviewed`。

`train.jsonl` 和 `dataset_info.json` 可作为 LLaMA-Factory 的 `audience_train` 数据源。`validation-prompts.json` 与 `test-prompts.json` 使用项目对照推理的 `id`、`users` 格式。`audit.jsonl` 包含逐条出处、时间段、审核者、准入结论及评分依据。`summary.json` 保存准入数量和渠道分布。

导出时会核对原媒体、冻结父数据集及已登记评测题，拦截已知同场、同音轨、同来源跨区和来话文字近重。另比对转写全文，连续 32 个归一化字符相同且至少含 10 个不同字符时，暂停导出并核对是否重剪。此项也比较未选进样本的录音片段。换个标题重传的视频仍需核实原场次，语义相同但换词的题需在封测前复核。已有训练配对可以在这个独立子集中再次选中，合入大数据集时按出处去重。后续重建时一起提供先前封存的清单。原文、截图、逐条审核和留出题保存在本机。

</details>

## 从资料入库到监督样本

将 `verify` 输出的 `.sources.json` 用作工作台数据集任务的来源。采集阶段写入可回放的证据与互动记录；已有数据集要先包含对应来源，才能导入原答配对。受证据约束的情境出题和审核可直接使用这些材料。

```sh
persona-loom media pairs "$MANIFEST" "$PAIR_DIR" "$SPEAKER" --use-readback
persona-loom media import-pairs "$ROLE_ID" "$DATASET_ID" "$MANIFEST" "$PAIR_RECEIPT"
persona-loom media coverage "$ROLE_ID" "$IMPORTED_DATASET_ID"
persona-loom media coverage "$ROLE_ID" "$IMPORTED_DATASET_ID" --balance
```

`PAIR_RECEIPT` 取配对命令实际返回的文件。只有能在两份转写中定位的主播读句才按实际读出来的话使用；重建来话单独标为模拟。独立审核要能从原答中指出它真正回应了什么。来源可支持说话风格、动作或口吻；事实与关系主张要另有对应依据。对多轮换工和中途改口，审核交接当轮的执行人、位置、物件和最后动作。

`coverage` 分训练与验证报告采集中可用的不同原答、实际监督轮数、逐字命中、可唯一定位的原答、音轨数，以及实录配对的来话出处。未受监督的上下文不计数；同一句能对应多个来源窗口时单列歧义。旧回执不能分清屏上来话和主播读句时标为 `observed_unspecified`。

默认只预览。加 `--balance` 会生成子版本：按同角色、音轨、相同时间窗和逐字原答分组，保留全部真实来话；只有模拟来话时，按稳定样本 ID 保留一条。不同时间窗、普通风格迁移、多个监督轮次和验证集保持原样。原数据集、封存测评题和来源仍可追溯。回执列出保留及移除的样本 ID；没有可整理项时返回当前版本。

决定再采什么时，先看已有录音中哪些还没变成监督样本，再区分是来话不清、原答不完整、说话人不确定还是审核拒收。只有确实缺少某种真实互动才补采对应场景。训练后仍须用独立新题检验这些样本是否改善了回复。

[灰泽满实录扩充与 v32 配对实验](history/2026-12-09-hazel-audience-sft-ab.md)

[从历史 v32 续训的跨场次实测与选点](history/2026-12-09-hazel-v32-casual-continuation.md)

[v32 的真实多轮与口头重复对照](history/2026-12-10-hazel-v32-real-context.md)

[观众换要求的整段选点与 v32 实测](history/2026-12-10-hazel-v32-live-request-changes.md)
