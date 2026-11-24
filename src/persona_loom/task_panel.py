"""The task page keeps stage controls visible and opens artifacts on demand."""

import html
import json
from pathlib import Path

from persona_data.loom.store import read_rows

from .contracts import STAGE_NAMES, STAGES
from .design_report import design_markdown
from .pilot_reader import pilot_cards
from .review_summary import review_summary

STATUS = {
    "pending": "待开始",
    "running": "进行中",
    "awaiting_approval": "待确认",
    "failed": "失败",
    "interrupted": "已中断",
    "cancelled": "已取消",
    "completed": "已完成",
}


PHASES = (
    ("准备数据集", ("identify", "research", "pilot", "dataset")),
    ("训练", ("prepare", "train")),
    ("测评", ("evaluate",)),
)
PHASE_INDEX = {stage: index for index, (_, stages) in enumerate(PHASES) for stage in stages}


def task_choices(catalog, role):
    choices = []
    for row in catalog.runs(role):
        index = PHASE_INDEX.get(STAGES[row["stage"]])
        phase = PHASES[index][0] if index is not None else "导出与发布"
        status = STATUS.get(row["status"], row["status"])
        choices.append((f"{row['id'][:8]} · {phase} · {status}", row["id"]))
    return choices


def render_phases(row=None):
    current = PHASE_INDEX.get(row["stage_name"], len(PHASES)) if row else None
    evaluation_only = bool(row and row.get("spec", {}).get("evaluation_version"))
    items = []
    for index, (label, _) in enumerate(PHASES):
        if evaluation_only and index < PHASE_INDEX["evaluate"]:
            state = "已跳过"
        elif current is not None and index < current:
            state = "已完成"
        elif index == current:
            state = STATUS.get(row["status"], row["status"])
        else:
            state = "未开始"
        active = ' aria-current="step"' if index == current else ""
        items.append(
            f'<li{active}><strong>{label}</strong><span>{html.escape(state)}</span></li>'
        )
    return '<ol class="pl-task-phases" aria-label="任务阶段">' + "".join(items) + "</ol>"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def inspect_overview(work, row):
    root = work.store.directory(row["id"])
    stage = row["stage_name"]
    label = f"{STAGE_NAMES[stage]} · {STATUS.get(row['status'], row['status'])}"
    header = render_phases(row) + f'<p class="pl-task-stage">{html.escape(label)}</p>'
    if row["error"]:
        header += f"<p>{html.escape(work.redact(row['error']))}</p>"
    with work.store.db() as db:
        conflict = db.execute(
            "SELECT 1 FROM events WHERE run_id=? AND kind='branch_head_conflict' LIMIT 1", (row["id"],)
        ).fetchone()
    if conflict:
        header += "<p>分支头已推进，本次结果已保留在版本树上。</p>"
    pilot = (root / "pilot.jsonl").is_file()
    cards = ""
    if pilot:
        cards = pilot_cards(root, load_json(root / "research.json"), load_json(root / "dataset-blueprint.json"))
    return header, pilot, cards


def inspect_details(work, row):
    root = work.store.directory(row["id"])
    research = load_json(root / "research.json")
    view = work.dataset_design(row["id"])
    displayed = {}
    stage = row["stage_name"]
    result = row["results"].get(stage, {}).get("result")
    if result:
        origin = work.store.artifact_directory(row, stage)
        displayed = {
            **result["summary"],
            "阶段产物": {k: str(origin / rel) for k, rel in result["artifacts"].items()},
        }
    if view.get("question_audit"):
        research["question_audit"] = view["question_audit"]
    documents = [[d["title"], d["url"], d["text_sha256"][:12]] for d in research.get("documents", [])]
    audit = review_summary(root)
    notes = (
        f"已接纳 **{audit['accepted']}** 段 · 候选拒收 **{audit['rejected']}** 次 · "
        f"审核回执校验失败 **{audit['protocol_failures']}** 次"
    )
    reasons = [[split, kind, work.redact(reason), count] for split, kind, reason, count in audit["reasons"]]
    trained = work.store.artifact_directory(row, "train")
    logs = []
    for path in (root / "worker.log", trained / "training.log"):
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 12000))
                logs.append(stream.read().decode("utf-8", errors="replace"))
    prepared = load_json(work.store.artifact_directory(row, "prepare") / "preparation.json")
    yaml = Path(prepared["native_yaml"]) if prepared.get("native_yaml") else None
    native = yaml.read_text(encoding="utf-8") if yaml and yaml.is_file() else ""
    answers = []
    for split in ("development", "heldout"):
        path = root / f"result-{split}/responses.jsonl"
        if path.is_file():
            answers.append(f"【{split}】\n" + path.read_text(encoding="utf-8"))
    samples = []
    if (root / "dialogues.jsonl").is_file():
        for record in read_rows(root / "dialogues.jsonl")[:50]:
            samples.append("【" + record["plan"]["id"] + "】\n"
                           + "\n".join(m["role"] + "\t" + m["content"] for m in record["messages"]))
    return (
        work.estimate(row["id"]), displayed, load_json(root / "identity.json"), documents, research,
        design_markdown(view), notes, reasons, "\n\n".join(samples), work.redact("\n".join(logs)), native,
        "\n\n".join(answers),
    )


EMPTY_DETAILS = ("", {}, {}, [], {}, "", "", [], "", "", "", "")


def render_tasks(gr, work, role, guarded, graph_revision):
    catalog = work.catalog
    options = task_choices(catalog, role)
    chosen = catalog.view(role).get("run")
    if chosen not in {ident for _, ident in options}:
        chosen = options[0][1] if options else None
    run = gr.Dropdown(label="当前角色的任务", choices=options, value=chosen, key=(role, "run"))
    initial = catalog.check_run(role, chosen) if chosen else None
    state = initial["status"] if initial else ""
    empty_header = render_phases() + "<p>暂无任务。</p>"
    header, has_pilot, preview = inspect_overview(work, initial) if initial else (empty_header, False, "")
    progress = gr.HTML(header, elem_classes=["pl-task-summary"])
    fingerprint = gr.State(initial["results"].get(initial["stage_name"], {}).get("fingerprint", "") if initial else "")
    with gr.Row():
        resume = gr.Button("开始或恢复", visible=state in {"pending", "failed", "interrupted", "cancelled"})
        approve = gr.Button("确认产物并继续", variant="primary", visible=state == "awaiting_approval")
        cancel = gr.Button("取消运行", visible=state == "running")
        refresh = gr.Button("刷新任务")
    notice = gr.Markdown(visible=False)
    with gr.Accordion("试样逐题审阅", open=bool(initial and initial["stage_name"] == "pilot"),
                      visible=has_pilot) as pilot:
        cards = gr.HTML(preview)
    with gr.Accordion("任务详情与高级操作", open=False) as detail:
        estimate = gr.Markdown()
        summary = gr.JSON(label="阶段产物")
        identities = gr.JSON(label="角色候选")
        with gr.Row():
            candidate = gr.Number(label="候选序号", value=0, precision=0)
            choose = gr.Button("选择候选")
        documents = gr.Dataframe(headers=["标题", "来源", "指纹"], interactive=False)
        evidence = gr.JSON(label="证据与审核回执")
        design = gr.Markdown()
        audit = gr.Markdown()
        reasons = gr.Dataframe(headers=["分区", "审核类型", "原因", "次数"], interactive=False)
        samples = gr.Textbox(label="完整数据抽样", lines=6, interactive=False)
        logs = gr.Textbox(label="日志", lines=5, interactive=False)
        native = gr.Code(label="LLaMA-Factory YAML", language="yaml", interactive=False)
        answers = gr.Textbox(label="评测原始回答", lines=5, interactive=False)
        with gr.Row():
            accepted = gr.Checkbox(label="接受本次模型效果")
            accept = gr.Button("记录试用结论")
        updates = gr.Code(label="修订任务选项", value="{}", language="json")
        revise = gr.Button("创建修订任务")
        with gr.Accordion("Hugging Face 发布", open=False):
            repo = gr.Textbox(label="目标仓库")
            tag = gr.Textbox(label="发布版本")
            private = gr.Checkbox(label="私有", value=True)
            publish = gr.Button("生成上传预览")

    details = [estimate, summary, identities, documents, evidence, design, audit, reasons, samples, logs, native, answers]
    main = [progress, fingerprint, resume, approve, cancel, pilot, cards]
    expanded = gr.State(False)
    last = gr.State(None)

    def role_design():
        return (*EMPTY_DETAILS[:5], design_markdown(work.dataset_design(role_id=role)), *EMPTY_DETAILS[6:])

    def snapshot(ident, is_expanded, *, reset_panel=False):
        row = catalog.check_run(role, ident) if ident else None
        if not row:
            return [empty_header, "", *[gr.update(visible=False)] * 4, "",
                    *(role_design() if is_expanded else EMPTY_DETAILS)]
        header, has_pilot, preview = inspect_overview(work, row)
        status = row["status"]
        result = row["results"].get(row["stage_name"], {})
        pilot_state = {"visible": has_pilot}
        if reset_panel:
            pilot_state["open"] = row["stage_name"] == "pilot"
        return [
            header, result.get("fingerprint", ""),
            gr.update(visible=status in {"pending", "failed", "interrupted", "cancelled"}),
            gr.update(visible=status == "awaiting_approval"),
            gr.update(visible=status == "running"), gr.update(**pilot_state), preview,
            *(inspect_details(work, row) if is_expanded else EMPTY_DETAILS),
        ]

    def load(ident, is_expanded):
        values = snapshot(ident, is_expanded, reset_panel=True)
        catalog.remember(role, "run", ident)
        return [*values, None]

    run.change(guarded(load), [run, expanded], [*main, *details, last], show_progress="hidden")
    run.input(lambda: gr.update(visible=False), None, notice, show_progress="hidden")
    detail.expand(guarded(lambda ident: (
        True, *(inspect_details(work, catalog.check_run(role, ident)) if ident else role_design())
    )), run, [expanded, *details], show_progress="minimal")
    detail.collapse(lambda: False, None, expanded, show_progress="hidden")

    def poll(ident, is_expanded, previous):
        if not ident:
            return [gr.skip()] * (len(main) + len(details) + 2)
        row = catalog.check_run(role, ident)
        if row["status"] == "running":
            work.store.recover()
            row = catalog.check_run(role, ident)
        root = work.store.directory(ident)
        files = ("pilot.jsonl", "pilot-question-audit.json")
        stamp = [ident, row["stage"], row["status"], row["error"],
                 row["results"].get(row["stage_name"], {}).get("fingerprint"),
                 *(p.stat().st_mtime_ns if p.is_file() else None for p in (root / name for name in files))]
        if previous == stamp and not (is_expanded and row["status"] == "running"):
            return [gr.skip()] * (len(main) + len(details) + 2)
        choices = gr.update(choices=task_choices(catalog, role)) if previous and previous[:3] != stamp[:3] else gr.skip()
        return [*snapshot(ident, is_expanded), stamp, choices]

    gr.Timer(4).tick(guarded(poll), [run, expanded, last], [*main, *details, last, run], show_progress="hidden")
    refresh.click(lambda ident: (gr.update(choices=task_choices(catalog, role), value=ident), None),
                  run, [run, last], show_progress="hidden")

    def with_run(fn):
        def action(ident, *args):
            catalog.check_run(role, ident)
            return fn(ident, *args)

        return guarded(action)

    def advance(ident, stamp, revision):
        row = catalog.check_run(role, ident)
        next_stage = row["stage"] + 1
        if next_stage < len(STAGES):
            work.check_gpu(STAGES[next_stage])
        work.approve(ident, stamp)
        if work.store.get(ident)["status"] == "pending":
            work.start(ident)
        return (gr.update(value="已确认。", visible=True), None,
                revision + 1 if row["stage_name"] == "train" else gr.skip())

    approve.click(guarded(advance), [run, fingerprint, graph_revision], [notice, last, graph_revision])

    def resume_task(ident):
        work.start(ident)
        return gr.update(value="已启动。", visible=True), None

    resume.click(with_run(resume_task), run, [notice, last])
    cancel.click(with_run(lambda ident: (gr.update(value=work.cancel(ident), visible=True), None)), run, [notice, last])
    choose.click(with_run(lambda ident, index: (work.choose_character(ident, index), None)), [run, candidate],
                 [fingerprint, last])
    accept.click(with_run(lambda ident, choice: (
        work.accept_quality(ident, choice), gr.update(value="已保存试用结论。", visible=True)
    )[-1]), [run, accepted], notice)

    def revision(ident, raw):
        child = work.revise(ident, json.loads(raw))
        return gr.update(choices=task_choices(catalog, role), value=child), gr.update(
            value=f"已创建修订任务 `{child[:8]}`。", visible=True
        )

    revise.click(with_run(revision), [run, updates], [run, notice])
    publish.click(with_run(lambda ident, r, v, p: (
        work.set_publication(ident, {"repo_id": r, "version": v, "private": p}),
        gr.update(value="已生成上传预览，可在阶段产物中查看。", visible=True), None
    )), [run, repo, tag, private], [fingerprint, notice, last])
    return run, notice
