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
