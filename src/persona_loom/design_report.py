"""Concise human view of the same curriculum used by the worker."""

import html

_PARTITIONS = {"train": "训练", "validation": "验证", "test": "留出"}
_USES = {"fact": "事实", "voice": "角色表达", "reaction": "情境反应"}


def _cell(value):
    return html.escape(str(value)).replace("|", "／").replace("\n", " ")


def design_markdown(view):
    b = view["blueprint"]
    definitions = b["competencies"]
    title = "本次生成使用的冻结设计" if view["mode"] == "frozen" else "按当前规则预览现有语料（只读）"
    if view["mode"] == "preparation":
        title = "开始出题前的语料准备清单（尚未读取原文）"
    state = "可为有依据的能力出题" if b["ready"] else "需先补充或修正资料"
    lines = [
        f"**{_cell(b['character'])} · {title}** · {_cell(b['version'])} · **{state}**", "",
        "| 分区 | 独立来源组 | 可用证据 | 计划考察的能力及题数 |",
        "| --- | ---: | --- | --- |",
    ]
    for split, info in b["splits"].items():
        uses = "、".join(f"{name} {info['inventory'].get(key, 0)}" for key, name in _USES.items())
        counts = "、".join(
            f"{_cell(definitions[k]['label'])} {n}" for k, n in info["planned_counts"].items() if n
        )
        lines.append(f"| {_PARTITIONS[split]} | {info['source_groups']} | {uses} | {counts or '—'} |")
    if b["ready"]:
        lines.extend(["", "表中为基础配额。冻结测评中需要在训练中出现的事实会占用知识题名额，实际接纳数见出题审核。"])
    if b["gaps"]:
        lines.extend(["", "| 分区 | 影响 | 缺少什么 | 要补的原文 |", "| --- | --- | --- | --- |"])
        gaps = b["gaps"]
        if not any(info["source_groups"] for info in b["splits"].values()):
            # At intake the same deficits apply to all partitions.
            gaps = [dict(g, split="all") for g in gaps if g["split"] == "train"
                    and g["competency"] in {"fact", "voice", "identity", "relationship", "situated_reaction"}]
            lines.extend(["| 全库 | 分区准备 | 需要独立验证与留出材料 | 预留不同来源的完整场景，转载与同场景改写放入同一分区。 |"])
        for gap in gaps:
            effect = "阻止生成" if gap["blocking"] else "覆盖限制"
            split = _PARTITIONS.get(gap["split"], "全库")
            lines.append(f"| {split} | {effect} | {_cell(gap['reason'])} | {_cell(gap['needed_source'])} |")
    if view.get("sample_cards"):
        lines.extend(["", "**计划题卡节选**", "",
                      "| 分区与题位 | 考察能力 | 出题情境 | 怎样判分 |",
                      "| --- | --- | --- | --- |"])
        cards = view["sample_cards"]
        for card in ([c for c in cards if c["split"] == "train"][:3] +
                     [c for c in cards if c["split"] == "validation"][:1]):
            lines.append(f"| {_PARTITIONS[card['split']]} {card['index'] + 1} | "
                         f"{_cell(definitions[card['competency']]['label'])} | {_cell(card['question_form'])} | "
                         + "、".join(_cell(c) for c in card["success_criteria"]) + " |")
    if "question_audit" in view:
        lines.extend(["", question_markdown(view["question_audit"])])
    return "\n".join(lines)


def question_markdown(audit):
    labels = {"accepted": "已接纳", "question_rejected": "出题退回", "awaiting_dialogue": "待通过对话审核",
              "dialogue_rejected": "对话退回"}
    lines = [
        (f"**实际样本** · 已接纳 {audit['accepted']} / {audit['target']} 段，"
         f"审题退回 {audit['screen_rejections']} 次。")
    ]
    # Show a manageable selection from both splits, retaining recent rejected examples.
    slots = audit["slots"]
    chosen = {s["slot"] for s in slots if s["result"] != "accepted"}
    for split in ("train", "validation"):
        chosen.update(s["slot"] for s in [r for r in slots if r["split"] == split][:3])
    for slot in [s for s in slots if s["slot"] in chosen][:12]:
        lines.extend(["", f"**{_cell(slot['slot'])} · {labels.get(slot['result'], _cell(slot['result']))}**",
                      "", f"用户开场「{_cell(slot['opening'])}」",
                      "", "判据：" + "、".join(_cell(c) for c in slot["success_criteria"])])
        for screening in slot["screenings"]:
            if screening["issues"]:
                lines.append("审题退回：" + "、".join(_cell(r) for r in screening["issues"]))
        for rejected in slot.get("dialogue_rejections", []):
            if rejected.get("reasons"):
                lines.append("对话退回：" + "、".join(_cell(r) for r in rejected["reasons"]))
    return "\n".join(lines)
