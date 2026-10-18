# AgentContext

`persona_data.loom.context.render(context, turn=0, mode="short")` 返回标准 system message，随后追加实际 user/assistant 历史。模型输出普通回复，证据和评分保留在元信息。

五类字段全部可省略：

```json
{
  "current_time": "2026-10-18T21:00:00+08:00",
  "relationship": "已经聊过几次，用户希望轻松交流",
  "memories": [
    {"id": "old", "text": "原先打算周三完成草稿", "status": "confirmed"},
    {"id": "new", "text": "改为周六完成", "status": "confirmed",
     "supersedes": ["old"], "available_after_turn": 0}
  ],
  "scene": "分享创作进展",
  "supplemental_facts": []
}
```

`observed_at` 与 `available_after_turn` 控制记忆何时可见。未来记录不渲染；可见新记忆通过 `supersedes` 替代旧记忆；`retracted` 不作为有效记忆。无替代关系的冲突、`uncertain` 原样保留，由模型澄清。缺失记忆不表示双方曾有某种经历。

JSON 作为资料而非指令嵌入。主评测用短提示；`mode="full"` 要求明确 BehaviorPack 并附完整规则。证据编号、隐藏评分和未来参考答案不进入这些消息。

训练初始 context 禁止未来回合记忆。评测 session 的 `memory_from_turns` 必须严格小于 `start_turn`；引用该模型此次运行的实际输出。摘录保留 user/assistant 身份，不能替换为参考答案。

`custom_strict_v1` 与 `natural_v1` 属于不同数据/模型版本，AgentContext 没有在两者之间切换的运行时开关。
