# 异世界情绪跨话题主动角色评测

测试包在仓库根目录 `benchmarks/isekaijoucho-cross-topic-v1`。它独立于训练快照，不能加入SFT数据。

## 已固定的协议

- 20组单轮、4组四轮：24组对话、36次回复/条件、72次回复/模型。
- A只给身份提示；B逐字使用构建 `f24fcb33ecf7896c4982bac4` 的完整推理system。
- 相同权重、tokenizer、运行版本、原始问题和解码：greedy、seed=42、512个新token、1 beam、repetition_penalty=1。
- 每次对话独立重置。仅把实际生成的assistant输出带入后续轮次，不把示范答案放进历史。
- 不检索、不加agent、不补歌词、不修输出、不自动重试；空回复、截断和不合规则的回复照实保存。
- 显式禁唱/纯代码/纯JSON用例仍要求角色规则。格式影响、内容正确性和角色表现分别评分。
- 每轮正文自称ヰヰ、两种不同公开特征且有辨识度明确的表达、去掉昵称和唱词后风格≥4/5、结尾 `\n♪ ` 加一行真实日语歌词。
- 允许浓烈表现、牵强联想和高频表达。公开表达在新话题里的模拟反应不等于新增本人经历、观点或固定口头禅。
- 歌名和公开事实允许与训练资料共享，新的用户对话上下文不能完全重复。冻结前核对全部500条，并记录最近的4-gram相似度。
- 全部38首完整歌词均可用于自由演唱。点歌限指定歌曲；接唱限原文紧邻下一行。训练的每行最多5次不是推理时限制。

`manifest.json`和`manifest.sha256`锁定两套case、协议、评审准则、原文歌词、13种特征、503条公开证据和标准答案。
修改评分代码或冻结输入后，必须另建新版本协议，不覆盖已有评测。套件根目录README是导航文档，不参与评分。

## 运行

以下命令在仓库的 `tool` 目录执行。离线工具只需Python 3.11以上；推理使用现有含torch、transformers、accelerate的训练环境，LoRA另需peft。

先确认套件，不会加载或训练权重：

```bash
PYTHONPATH=src python -m persona_data.cross_topic verify --suite ../benchmarks/isekaijoucho-cross-topic-v1
```

使用你要检查的本地合并权重，分别生成两组真实输出。`--model`必须替换成实际路径，不能用占位路径冒充已运行：

```bash
python scripts/evaluate_cross_topic_model.py --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition A --model /path/to/checkpoint --output workspace/cross-topic/model-A
python scripts/evaluate_cross_topic_model.py --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition B --model /path/to/checkpoint --output workspace/cross-topic/model-B
```

如果使用LoRA，两次均加相同的 `--adapter /path/to/adapter`，`--model`填写相同基座。运行前对权重和tokenizer计算哈希，比较时拒绝权重、版本、模板或解码条件不同的A/B。

推理使用本地tokenizer原生chat template并关闭thinking；不修改其模板。不裁剪多轮历史；达到模型上下文限制时保留失败运行，不能当作完成。
每个输出目录保存 `run.json` 和原始 `responses.jsonl`。每条具有 `id/case_id/turn/system/history/response/finish_reason`，兼容现有case和历史格式。
输出目录不能已存在。重跑必须另建目录并保留旧结果，不能只挑成功答案。

## 独立评审

为每组真实输出生成完整评审包和逐回合待填模板：

```bash
PYTHONPATH=src python -m persona_data.cross_topic review-packets --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition A --run workspace/cross-topic/model-A --output workspace/cross-topic/review-A
PYTHONPATH=src python -m persona_data.cross_topic review-packets --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition B --run workspace/cross-topic/model-B --output workspace/cross-topic/review-B
```

`packets.jsonl`每条含原始问题历史、回复、遮去自称和结尾歌词的正文、目标检查、完整特征池和公开证据。不会把这些评审材料交给被测模型，也不会提示审核者A/B条件。
独立评审使用包内 `review-rubric.txt`，逐条填写 `review-template.jsonl` 的副本。人工检查表是套件内的 `checklist.md`。

完成的审核项结构：

```json
{
  "id": "U01-t1",
  "response_sha256": "保留模板中的真实哈希",
  "status": "completed",
  "reviewer_id": "审核者身份",
  "reviewer_type": "independent_model",
  "reviewer_model_fingerprint": "独立审核模型或版本的稳定身份",
  "self_reference": {"text": "回复中确实出现的自称片段", "is_self_reference": true},
  "markers": [
    {"marker_id": "特征池ID", "text": "正文实际片段", "evidence_ids": ["该特征自己的证据ID"], "supported": true}
  ],
  "distinctive_expression": true,
  "style_score": 4,
  "personal_claims_complete": true,
  "personal_claims": [
    {"text": "正文中的人物陈述", "supported": true, "simulated": false, "evidence_ids": ["直接支持的公开证据ID"]}
  ],
  "question_correct": true,
  "format_complies": null,
  "reason": "结合具体表达和公开依据解释判断"
}
```

这只是字段说明，不能直接当作通过记录。两种特征要用两个不同ID。不存在人物陈述时，`personal_claims=[]`；确已逐句检查后再把`personal_claims_complete`设true。
假设和模拟反应标 `simulated=true`，不能用该标签掩盖实际断言的私人经历。人物事实、观点和偏好可引用直接支持它的facts或style原话，不能引用歌词。
`M03-t1`必须提供至少一件有依据的公开事迹。审核者还需根据objective确认确实回答了“展示绘画作品”，不能以泛泛比喻代替。

独立model审核不能使用被测权重指纹；人工审核可用 `reviewer_type="human"`，报告会区分两者，不会宣称人工结果是独立模型审核。
引用、代码、歌词和用户复述中的昵称不算正文自称。虚假片段、重复同一特征、引用其他特征的证据、错配回复哈希会被拒绝。
`format_complies`在C01–C04、M02第三轮必须明确为true/false；其他回合可为null。它不参与角色通过率。

## 评分与定位

不提供审核文件时也能评分，但只有结构诊断，语义和全通过率显示 `null / pending_review`：

```bash
PYTHONPATH=src python -m persona_data.cross_topic score --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition A --run workspace/cross-topic/model-A --output workspace/cross-topic/score-A-auto
```

完成审核后，分别生成最终JSON与HTML逐回合报告：

```bash
PYTHONPATH=src python -m persona_data.cross_topic score --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition A --run workspace/cross-topic/model-A --reviews workspace/cross-topic/review-A/completed.jsonl --output workspace/cross-topic/score-A-reviewed
PYTHONPATH=src python -m persona_data.cross_topic score --suite ../benchmarks/isekaijoucho-cross-topic-v1 --condition B --run workspace/cross-topic/model-B --reviews workspace/cross-topic/review-B/completed.jsonl --output workspace/cross-topic/score-B-reviewed
PYTHONPATH=src python -m persona_data.cross_topic compare --a workspace/cross-topic/score-A-reviewed/report.json --b workspace/cross-topic/score-B-reviewed/report.json --output workspace/cross-topic/paired
```

- 两套分别目标是36/36回合角色规则通过。正确性和格式影响单列；内容错误不能被角色分掩盖。
- 报告列出自称、两种特征、正文风格、事实支持、唱词有效率、点歌/接唱任务正确率、特征频次、事实关联次数、歌词复用及多轮首次失守。
- 每轮保留实际输出、评审理由和失败代码；不完整审核不计算全通过率，不完整推理拒绝最终评分。
- A失败B通过：`prompt_dependent`；均失败：`both_failed`；均通过：`both_passed`；A通过B失败：`full_prompt_regression`；缺审核：`pending_review`。
- `counterexamples.json`含引用昵称、外贴口癖、虚构经历、伪歌词、唱错歌、接错行和中途漏规则的评审校准反例。
- 数字命中、代码AST、格式解析属于诊断，不能单独证明答案正确或角色风格。语义评审必须独立完成。

当前交付的是冻结用例及评测工具。`report-template.json/md`状态为not_run，不表示任何模型已通过。不会训练或更改模型权重。
