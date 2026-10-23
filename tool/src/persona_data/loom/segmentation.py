"""Causal conversation boundaries; never truncate tokens or copy future responses."""
from ..models import digest
from .context import student_prefix
from .contracts import DialogueRecord, Memory, Transform


def segment(record: DialogueRecord, count_messages, cutoff_len, summarize_prefix):
    """summarize_prefix receives only completed prior turns, never future text.

    It returns verified agent memories. A caller may use exact excerpts or a
    separately reviewed extraction. Every new segment is an independent candidate
    requiring review; original reviews cannot certify a new context.
    """
    body = [m for m in record.messages if m.role != "system"]
    results, start = [], 0
    while start < record.plan.turns:
        prefix = [m.model_dump() for m in body[:2 * start]]
        context = record.plan.context.model_copy(deep=True)
        if prefix:
            memories = summarize_prefix(prefix)
            for memory in memories:
                memory = Memory.model_validate(memory)
                if memory.available_after_turn > start:
                    raise ValueError("Summary contains future memory")
                context.memories.append(memory.model_copy(update={"available_after_turn": 0}))
        # A causal summary is context-only data, never a new identity instruction.
        # Identity-focus coverage is reviewed on the complete logical conversation.
        # A later segment need not repeat a probe that already occurred earlier.
        segment_plan = record.plan.model_copy(update={
            "student_system_mode": "context_only" if prefix else record.plan.student_system_mode,
            "identity_focus": None}) if record.plan.input_policy else record.plan
        system = student_prefix(segment_plan, context=context)
        end = start
        while end < record.plan.turns:
            messages = [*system, *body[start * 2:(end + 1) * 2]]
            if count_messages([m.model_dump() for m in messages]) > cutoff_len:
                break
            end += 1
        if end == start:
            raise ValueError("One complete turn plus causal context exceeds cutoff; redesign the recipe")
        targets = [i - start for i in record.supervised_assistant_indices if start <= i < end]
        if targets:
            key = record.id + f":segment:{start}:{end}"
            plan = segment_plan.model_copy(update={"id": key, "turns": end - start, "context": context})
            raw = record.model_dump(mode="json")
            raw.update(id=key, conversation_id=record.conversation_id or record.plan.id,
                       plan=plan.model_dump(mode="json"),
                       messages=[m.model_dump() for m in [*system, *body[start * 2:end * 2]]],
                       supervised_assistant_indices=targets,
                       annotations=[a.model_copy(update={"assistant_index": a.assistant_index - start}).model_dump()
                                    for a in record.annotations[start:end]],
                       reviews=[], lineage=[*raw["lineage"], Transform(
                           operation="rewrite", parent_ids=[record.id], actor="causal-segmentation",
                           prompt_hash=digest(prefix)).model_dump()])
            results.append(DialogueRecord.model_validate(raw))
        start = end
    return results


def segment_file(store, teacher, records_path, factory_python, model, output, cutoff_len=4096):
    from pathlib import Path

    from ..models import StrictModel
    from .generation import review_dialogue
    from .store import read_rows, write_rows
    from .tokenization import counts

    class Selection(StrictModel):
        message_indices: list[int]

    def summarize(prefix):
        chosen, _, _ = teacher.call("causal_memory_selection",
            "只从已完成的历史中选择最多四条对后续理解重要的消息编号。优先最新更正、用户目标、约定和边界。"
            "不要生成新记忆文本；只能选择输入中的编号。",
            {"history": [{"index": i, **message} for i, message in enumerate(prefix)]}, Selection)
        ids = chosen.message_indices
        if len(ids) > 4 or len(ids) != len(set(ids)) or any(i < 0 or i >= len(prefix) for i in ids):
            raise ValueError("Invalid causal memory selection")
        return [Memory(id=f"prior-message-{i}", text=prefix[i]["role"] + "：" + prefix[i]["content"]).model_dump()
                for i in sorted(ids)]

    cache = {}
    def count(messages):
        key = digest(messages)
        if key not in cache:
            cache[key] = counts(factory_python, model, conversations=[messages])["conversations"][0]
        return cache[key]

    if Path(output).exists():
        raise ValueError("Segment output already exists")
    results = []
    for raw in read_rows(records_path):
        record = DialogueRecord.model_validate(raw)
        if count([m.model_dump() for m in record.messages]) <= cutoff_len:
            results.append(record)
            continue
        parts = segment(record, count, cutoff_len, summarize)
        # Do not accept both the original and its segments into the same release.
        for part in parts:
            reviewed = review_dialogue(store, teacher, part)
            results.append(reviewed)
    write_rows(output, results)
    return {"segments": len(results), "output": str(output), "accepted": sum(
        bool(r.reviews) and all(j.accepted for j in r.reviews) for r in results),
            "next": "publish --records OUTPUT with a separate recipe/release"}
