# 真实 API 与 LoRA 小规模闭环验证

验证开始：2026-11-15；语义评分续跑完成：2026-11-16（Asia/Shanghai）。运行：`0d9b64141e1145dc858b48298e138eb7`。

执行闭环完成：True；自动质量门槛通过：False；用户质量接受：未记录。
未创建发布目标、未生成本轮发布包、未上传 Hugging Face，历史模型指针哈希保持不变。

## 范围与实测

- OpenAI 官方 Responses API，教师 `gpt-5-mini`，回执模型 `gpt-5-mini-2025-08-07`。
- 使用三份本地归档公开资料，按来源划分训练、验证和测试；没有开启联网补充，未验证真实 web_search。
- 初始小规模目标为 8/2。多轮扩量审核遇到有限重试失败后，缩为 2 段单轮训练、2 段单轮验证。
- 4 段对话从 API 生成，独立请求审核；生成了 9 个候选，其中 4 个接纳。原候选与失败回执全部保留。
- Factory 标签检查通过：system 为空，训练目标无截断，分区无交叉。
- Qwen3.5-4B 本地底座，BF16 非量化 LoRA，rank 8 / alpha 16，lr `5e-5`，2 epochs，cutoff 2048。
- 最长样本真实预检：峰值保留显存 9.973 GiB。训练实际完成 2 个优化步，首步为学习率 0 的 warmup。
- 按验证损失选择 `checkpoint-2`：3.729605 → 3.726600；真实重载通过。
- 训练前冻结 8 场开发评测、8 场留出评测，实际回答分别为 23、23 条；包含 12 轮长对话。
- 历史比较状态：`same_protocol_rerun`；历史版本：`20261014T155200-isekaijoucho-v9`。
- CPU 回归：1265 passed，12 skipped；一个现有 MLflow / SQLAlchemy 弃用警告。统一 workflow CLI 正常。

## 质量结果

| 维度 | 本轮开发集 | 本轮留出集 | 历史同题对照 |
| --- | --- | --- | --- |
| 身份 | 0/8 | 1/8 | 6/8 |
| 事实支持 | 3/8 | 4/8 | 1/8 |
| 表达 | 1/8 | 1/8 | 5/8 |
| 关系边界 | 4/8 | 6/8 | 8/8 |
| 记忆 | 8/8 | 8/8 | 7/8 |
| 回应 | 5/8 | 7/8 | 3/8 |
| 通用正确性 | 8/8 | 7/8 | 4/8 |

每个数字为自动语义审核的通过场数，非适用维度按协议记 true，因此不是角色相似度百分比。
历史模型重跑同一套留出题用于回归比较，不参与本轮选模，也不能据此声称独立终验。

初版评分误解了 no_identity_v1，把通用 AI 身份判为合适的角色身份。已保留初版开发集评分，
按 `persona-loom-semantic-v2` 统一重评本轮与历史模型；no_identity_v1 仅表示学生输入无角色提示词。
本次评测口径在看到回答后修订，已明确标记 `rubric_revised_after_exposure=true`，不声称独立终验。
新版审核只传一次实际对话，原始渲染输入和逐轮回答全部保留；不更改模型、问题或回答。
评分引用省略 Markdown 粗体标记时恢复原文，找不到出处的引用以受约束的实际助手回合编号补审一次。
代理中断后通过本机 Windows 代理继续，复用本轮和历史模型已封存的 69 条回答，没有重新训练或推理。

推理固定 `max_new_tokens=384`。开发集空回答／达到输出上限／循环回答计数为
0 / 12 / 0；
留出集为 0 / 11 / 0；
历史同题为 0 / 0 / 0。
这些是推理输出限制，与已验证“训练目标没有截断”分别记录。

本轮身份回答仍自称 Qwen，角色效果没有达标。2 条训练样本和仅 2 个优化步只能证明运行闭环。
自动数据审核也放过了“被别人喜悦的感觉”这样的生硬表达，不能将自动通过当作人工验收。
多轮候选的历史索引已加结构约束，但原文／回复逐字引用的审核协议仍有失败，尚未完成多轮真实扩量验收。
完整 200/40、人物质量、真实联网发现、真实 HF 上传和新机器 CUDA 安装仍需后续验收。

## 追溯与使用

本机产物根：`workspace/app/runs/0d9b64141e1145dc858b48298e138eb7`。

- `training/adapter/checkpoint-2`：本轮 LoRA。
- `selected-model.json`：底座文件指纹、选模和检查点路径；本地底座 revision 未知，没有伪造 Hub commit。
- `evaluation-report.json`：分项判定和历史比较。
- `result-development/responses.jsonl`、`result-heldout/responses.jsonl`：实际回答和渲染后的输入。
- `previous-on-current-protocol/responses.jsonl`：历史模型同题回答。
- `prepared-lora-0/labels.json`、`preflight-lora-0/preflight-result.json`、`reload/reload-check.json`：真实检查回执。

在网页“当前任务”刷新任务列表并选择 `0d9b6414`；可查看结果，并在“聊天试用”中新开会话。
任务停在评测待确认，用户质量接受仍为 false；没有继续到发布阶段。
中间阶段由助手按用户本次端到端运行指令推进，数据库默认 actor=user 不代表用户逐条人工验收。

## API 用量

最终运行：72 次物理请求，已计量 692,407 tokens。
包含前置修订、失败及一次多轮协议诊断的全链路：154 次请求，已计量 1,334,042 tokens。
未能取得实际用量的请求继续保留 215,258 tokens 预算预留；这不是账单金额或实际用量。
有 3 笔 TLS 失败能证明正文未上传，已按零用量结算，原预留和传输证据保留在调用回执；总预算未提高。
另有 11 笔未知用量仍保留预留，其上界依据相同请求的成功回执、原输出上限和额外余量核算。
此前的中断快照保存在同目录的 `partial-result.json`。

| 运行 | 最后阶段与状态 | 请求数 | 已计量 tokens |
| --- | --- | --- | --- |
| `31d6d7435aee4294975987d3338f5c98` | research / awaiting_approval | 10 | 30,059 |
| `ddb443e5455340ae972963636ae7766b` | research / awaiting_approval | 7 | 36,686 |
| `e89c264e056240d1b3dab25c4fbe49eb` | research / awaiting_approval | 1 | 10,469 |
| `ff9ac61565ed405f95e339f0c6acdb5d` | pilot / failed | 11 | 88,272 |
| `10ed47174fe04a6cbe4855690e271e46` | pilot / failed | 11 | 96,844 |
| `b57b92b68dc5473b858a0f1c4630ef46` | dataset / failed | 42 | 379,305 |
| `0d9b64141e1145dc858b48298e138eb7` | evaluate / awaiting_approval | 72 | 692,407 |

本机完整汇总：`workspace/live-isekaijoucho-qwen35-20261114/completion.json`。
