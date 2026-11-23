"""Version selection, local chat, and the existing task flow for one role."""

import json
import shutil
from html import escape
from pathlib import Path

from persona_data.loom.store import file_hash

from .base_models import base_choices
from .contracts import assets_root
from .model_actions import assessment_details, export_version, start_version_task
from .task_panel import render_tasks, task_choices
from .version_tree import render_tree, short_ids

ADVANCED_OPTIONS = {
    "train_count", "validation_count", "pilot_count", "eval_cases_per_split", "epochs", "seed",
    "cutoff_len", "template", "max_pages", "search_rounds", "request_limit", "token_limit",
    "output_token_limit", "revision",
}
NEW_DATA = "new"
LIVE_PREVIEW = {"starting", "ready", "generating", "stopping"}
PREVIEW_LABELS = {"starting": "加载中", "ready": "可对话", "generating": "正在生成", "stopping": "正在卸载"}


def render_role(gr, work, profile, guarded):
    rid, cat = profile["id"], work.catalog
    preview = work.preview
    models_page, tasks_page = rid + "-models", rid + "-tasks"
    lane = rid + "-version-interaction"
    assets = assets_root()
    default = work.settings.default_model() or str(assets / "models/Qwen3.5-9B")

    def models(value):
        return base_choices(cat.versions(rid), default, value, assets=assets)

    def selected(base, ident):
        if not ident:
            raise ValueError("请先在版本树中选择一个版本。")
        item = cat.version(rid, ident)
        if item["base"]["sha256"] != base:
            raise ValueError("所选版本与当前底座不同，请重新选择。")
        return item

    def initial_version(base, prefer=None):
        items = cat.versions(rid, base)
        by_id = {v["id"]: v for v in items}
        for ident in (prefer, cat.view(rid).get("version"), cat.preference(rid, base)):
            if ident in by_id:
                return by_id[ident]
        return next((v for v in items if cat.has_model_files(v)), items[0] if items else None)

    saved = cat.view(rid)
    choices, initial_base, _ = models(saved.get("base"))
    item = initial_version(initial_base)
    ident = item["id"] if item else None
    initial_history = cat.conversation(rid, ident) if ident else []

    def model_controls(item, status):
        usable = bool(item and cat.has_model_files(item))
        current = bool(item and (status.role, status.version) == (rid, item["id"]))
        current_live = status.phase in LIVE_PREVIEW
        ready = current and status.phase == "ready"
        if current_live:
            scope = cat.role(status.role)
            labels = short_ids(cat.versions(status.role))
            label = labels.get(status.version, status.version[:8])
            line = f"{PREVIEW_LABELS[status.phase]} · {scope['name']} · `{label}`"
        elif status.phase == "failed":
            line = "启动或推理失败 · " + escape(status.message)
        else:
            line = "试聊已停止"
        if item and not usable:
            line += " · 所选版本缺少模型文件"
        return (
            line,
            gr.update(
                value="切换并启动" if current_live and not current else "启动试聊",
                interactive=usable and (not current_live or (not current and status.phase == "ready")),
            ),
            gr.update(visible=current_live, interactive=status.phase != "stopping"),
            gr.update(interactive=ready),
            gr.update(interactive=ready),
            gr.update(interactive=bool(item) and status.phase != "generating"),
            gr.update(interactive=usable),
            (status.role, status.version) if current_live else ("", ""),
        )

    with gr.Tabs(selected=models_page, key=(rid, "page")) as pages:
        with gr.Tab("版本与试聊", id=models_page):
            with gr.Row(elem_classes=["pl-model-layout"]):
                with gr.Column(scale=3, min_width=225, elem_classes=["pl-version-picker"]):
                    base = gr.Dropdown(
                        label="底座模型", choices=choices, value=initial_base,
                        filterable=False, key=(rid, "base"),
                    )
                    gr.Markdown("#### 版本树")
                    tree = gr.HTML(render_tree(cat.versions(rid, initial_base), ident, cat.has_model_files),
                                   elem_classes=["pl-version-scroll"])
                    picked = gr.Textbox(value=ident or "", show_label=False, elem_classes=["pl-version-input"],
                                        interactive=True)
                    cont = gr.Button("续训", interactive=bool(item and cat.has_model_files(item)))
                with gr.Column(scale=7, min_width=340):
                    version = gr.State(ident)
                    target = gr.State(("", ""))
                    status_line = gr.Markdown("试聊已停止", elem_classes=["pl-preview-status"])
                    with gr.Row():
                        start = gr.Button("启动试聊", variant="primary",
                                          interactive=bool(item and cat.has_model_files(item)))
                        stop = gr.Button("停止试聊", visible=False)
                    chatbot = gr.Chatbot(value=initial_history, type="messages", show_label=False,
                                        height=390, elem_classes=["pl-chat"], label="试聊对话")
                    with gr.Row(elem_classes=["pl-chat-composer"]):
                        message = gr.Textbox(label="消息", placeholder="输入要测试的消息",
                                             scale=5, lines=1, max_lines=3, min_width=160,
                                             container=False, show_label=False, interactive=False)
                        send = gr.Button("发送", size="sm", scale=0, min_width=70, interactive=False)
                        clear = gr.Button("清空对话", size="sm", scale=0, min_width=94, interactive=bool(item))
            with gr.Accordion("模型详情与操作", open=False) as model_details:
                info = gr.JSON(label="版本信息")
                assessment = gr.JSON(label="评测记录")
                with gr.Row():
                    evaluate = gr.Button("测评所选版本")
                    favorite = gr.Button("设为常用版本")
                    export = gr.Button("导出本地 LoRA")
                with gr.Row():
                    fork_name = gr.Textbox(label="分支名")
                    fork = gr.Button("为所选版本命名分支")
                model_notice = gr.JSON(label="操作结果", visible=False)
        with gr.Tab("任务", id=tasks_page):
            with gr.Accordion("从底座新建训练", open=False) as form:
                form_state = gr.State({})
                training_base = gr.Textbox(label="训练底座（HF ID 或本地目录）", visible=False)
                dataset = gr.Dropdown(label="训练数据", choices=[])
                comparison = gr.Dropdown(label="对照版本（可选）", choices=[], visible=False)
                with gr.Column(visible="hidden") as source_fields:
                    refs = gr.Textbox(label="参考资料路径或链接", lines=2)
                    uploads = gr.File(label="补充资料", file_count="multiple", type="filepath",
                                      file_types=[".txt", ".md", ".pdf", ".jsonl", ".srt", ".vtt"])
                    pack = gr.Checkbox(label="使用已审核角色资料包", visible=bool(profile.get("source_registry")))
                    online = gr.Checkbox(label="联网补充", value=True)
                with gr.Accordion("高级配置", open=False):
                    backend = gr.Dropdown(label="教师", choices=[("Codex CLI", "codex"), ("OpenAI API", "openai")],
                                          value="codex")
                    teacher = gr.Textbox(label="生成与审核模型", value="gpt-6.1-sol")
                    search = gr.Textbox(label="检索模型", value="gpt-4.1")
                    timeline = gr.Textbox(label="资料时间范围", value=profile.get("canon_cutoff", "以确认的资料范围为准"))
                    listener = gr.Textbox(label="对话对象", value=profile.get("interlocutor", "新认识的聊天对象"))
                    name = gr.Textbox(label="目标分支", value="main")
                    advanced = gr.Code(label="任务选项", value="{}", language="json")
                with gr.Row():
                    create = gr.Button("创建任务", variant="primary", interactive=False)
                    close_form = gr.Button("收起")
            graph_revision = gr.State(0)
            run, task_notice = render_tasks(gr, work, rid, guarded, graph_revision)

    expanded = gr.State(False)
    controls = [status_line, start, stop, message, send, clear, cont, target]
    metadata = [info, assessment, evaluate, favorite, export, fork]

    def model_metadata(item):
        if not item:
            return {}, {}, *[gr.update(interactive=False)] * 4
        display = dict(item)
        if not cat.has_model_files(item) and not item.get("missing"):
            display["missing"] = ["版本或底座文件当前不可用"]
        base_hash = item["base"]["sha256"]
        display["分支头"] = cat.branches(rid, base_hash)
        display["常用版本"] = cat.preference(rid, base_hash)
        toggle = gr.update(interactive=cat.has_model_files(item))
        return display, assessment_details(cat, rid, item["id"]), toggle, toggle, toggle, toggle

    def selection(base_key, item, show_detail):
        chosen = item["id"] if item else None
        cat.remember(rid, "base", base_key)
        cat.remember(rid, "version", chosen)
        status, start_state, stop_state, input_state, *buttons = model_controls(item, preview.status())
        input_state["value"] = ""
        return [
            chosen, chosen or "", render_tree(cat.versions(rid, base_key), chosen, cat.has_model_files),
            cat.conversation(rid, chosen) if chosen else [], status, start_state, stop_state, input_state, *buttons,
            *(model_metadata(item) if show_detail else [gr.skip()] * len(metadata)),
        ]

    outputs = [version, picked, tree, chatbot, *controls, *metadata]

    def switch_base(key, show_detail):
        return selection(key, initial_version(key), show_detail)

    def choose_version(key, ident, show_detail):
        return selection(key, selected(key, ident), show_detail)

    def refresh_tree(key, committed, show_detail):
        choices, key, _ = models(key)
        return [gr.update(choices=choices, value=key), *selection(key, initial_version(key, committed), show_detail)]

    base.input(guarded(switch_base), [base, expanded], outputs, concurrency_id=lane,
               trigger_mode="always_last", show_progress="hidden")
    picked.input(guarded(choose_version), [base, picked, expanded], outputs,
                 concurrency_id=lane, show_progress="hidden", api_name=False)
    graph_revision.change(guarded(refresh_tree), [base, version, expanded], [base, *outputs],
                          concurrency_id=lane, show_progress="hidden")

    def poll_model(key, chosen, last):
        item = cat.version(rid, chosen) if chosen else None
        if item and item["base"]["sha256"] != key:
            # The dropdown changes before its handler commits the scoped version selection.
            return [gr.skip()] * (len(controls) + 1)
        status = preview.status()
        stamp = [key, chosen, status.phase, status.role, status.version, status.message,
                 bool(item and cat.has_model_files(item))]
        if stamp == last:
            return [gr.skip()] * (len(controls) + 1)
        return [*model_controls(item, status), stamp]

    last = gr.State(None)
    gr.Timer(1.5).tick(guarded(poll_model), [base, version, last], [*controls, last],
                       show_progress="hidden", api_name=False)

    def start_model(key, chosen, previous):
        selected(key, chosen)
        preview.start(rid, chosen, previous=previous)

    start.click(guarded(start_model), [base, version, target], None,
                concurrency_id=lane, show_progress="minimal", api_name=False)
    stop.click(guarded(lambda expected: preview.stop(expected=expected)), target, None,
               show_progress="minimal", api_name=False)

    def chat(key, chosen, text):
        selected(key, chosen)
        return preview.chat(rid, chosen, text), ""

    gr.on([send.click, message.submit], guarded(chat), [base, version, message], [chatbot, message],
          concurrency_id=lane, show_progress="minimal", api_name=False)

    def clear_history(key, chosen):
        selected(key, chosen)
        cat.save_chat(rid, chosen, cat.conversation(rid, chosen), [])
        return []

    clear.click(guarded(clear_history), [base, version], chatbot, concurrency_id=lane, api_name=False)
    model_details.expand(guarded(lambda key, chosen: (True, *model_metadata(selected(key, chosen) if chosen else None))),
                         [base, version], [expanded, *metadata], show_progress="minimal")
    model_details.collapse(lambda: False, None, expanded, show_progress="hidden")

    def action(fn):
        def invoke(key, chosen, *args):
            selected(key, chosen)
            return gr.update(value=fn(chosen, *args), visible=True)

        return guarded(invoke)

    export.click(action(lambda v: export_version(work, rid, v)), [base, version], model_notice)
    favorite.click(action(lambda v: {"常用版本": cat.favorite(rid, v)}), [base, version], model_notice)
    fork.click(action(lambda v, n: {"已登记分支": cat.fork(rid, v, n)}), [base, version, fork_name], model_notice)

    def open_form(mode, key, chosen):
        item = selected(key, chosen) if mode != "fresh" else None
        if item and not cat.has_model_files(item):
            raise ValueError("所选版本缺少模型文件。")
        choices = [(ds["name"], ds["id"]) for ds in cat.datasets(rid)
                   if all(Path(path).is_file() for path in ds["paths"].values())]
        preferred = item.get("dataset") if item else None
        if preferred not in {ident for _, ident in choices}:
            preferred = None
        if mode != "evaluate":
            choices.insert(0, ("从参考资料生成", NEW_DATA))
            preferred = preferred or NEW_DATA
        state = {"mode": mode, "version": chosen if item else None}
        model = ""
        if mode == "fresh":
            _, current, paths = models(key)
            model = paths[current]
            label = "从底座新建训练"
        else:
            label = ("续训" if mode == "continue" else "行为测评") + " · " + short_ids(cat.versions(rid, key))[chosen]
        return (
            gr.update(selected=tasks_page), gr.update(label=label, open=True), state,
            gr.update(value=model, visible=mode == "fresh"),
            gr.update(choices=choices, value=preferred, label="评测题集" if mode == "evaluate" else "已审核数据集"),
            gr.update(visible=mode == "evaluate", choices=[
                (short, ident) for ident, short in short_ids(cat.versions(rid, key)).items() if ident != chosen
            ], value=None),
            gr.update(visible=preferred == NEW_DATA),
            gr.update(visible=mode == "fresh"),
            gr.update(value="创建续训任务" if mode == "continue" else "创建任务", interactive=True),
        )

    form_outputs = [pages, form, form_state, training_base, dataset, comparison, source_fields, name, create]
    for button, mode in ((cont, "continue"), (evaluate, "evaluate")):
        def prompt_form(key, chosen, mode=mode):
            return open_form(mode, key, chosen)

        button.click(guarded(prompt_form), [base, version], form_outputs, concurrency_id=lane)

    def open_fresh(key, chosen, state):
        if state:
            return [gr.skip()] * len(form_outputs)
        return open_form("fresh", key, chosen)

    form.expand(guarded(open_fresh), [base, version, form_state], form_outputs, concurrency_id=lane)

    reset_outputs = [form, form_state, create]

    def reset_form():
        return gr.update(label="从底座新建训练", open=False), {}, gr.update(interactive=False)

    close_form.click(reset_form, None, reset_outputs, concurrency_id=lane)
    form.collapse(reset_form, None, reset_outputs, concurrency_id=lane)
    dataset.input(lambda ds: gr.update(visible=ds == NEW_DATA), dataset, source_fields)

    def launch(state, model, ds, other, paths, files, use_pack, online, backend, teacher, search,
               timeline, listener, branch, raw):
        if not state:
            raise ValueError("请先选择任务类型。")
        opts = json.loads(raw)
        if not isinstance(opts, dict) or opts.keys() - ADVANCED_OPTIONS:
            raise ValueError("高级配置含未知字段。")
        opts.update(teacher_backend=backend, teacher_model=teacher, search_model=search,
                    canon_cutoff=timeline, interlocutor=listener)
        mode = state["mode"]
        model = (model or "").strip()
        if mode == "fresh" and not model:
            raise ValueError("请填写训练底座的 HF ID 或本地目录。")
        ds = "" if ds == NEW_DATA else (ds or "")
        if mode == "evaluate" and not ds:
            raise ValueError("请选择带冻结题集的已审核数据。")
        if mode != "evaluate" and not ds:
            sources = [x.strip() for x in paths.splitlines() if x.strip()]
            for filename in files or []:
                p = Path(filename)
                dest = work.store.home / "imports" / (file_hash(p) + p.suffix.lower())
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(p, dest)
                sources.append(str(dest))
            opts.update(sources=sources, use_role_pack=use_pack, supplement_web=online)
        if mode == "fresh":
            new_id = work.create({**opts, "role_id": rid, "character": profile["name"], "world": profile["world"],
                                  "model": model, "dataset_id": ds or "", "branch": branch})
            work.start(new_id)
        else:
            if mode == "evaluate":
                work.check_gpu("evaluate")
            new_id = start_version_task(work, rid, state["version"], ds or "", evaluate=mode == "evaluate",
                                        comparison=other or "", **opts)
        cat.remember(rid, "run", new_id)
        return (gr.update(choices=task_choices(cat, rid), value=new_id), *reset_form(),
                gr.update(value=f"已创建任务 `{new_id[:8]}`。", visible=True))

    create.click(guarded(launch),
                 [form_state, training_base, dataset, comparison, refs, uploads, pack, online, backend, teacher, search,
                  timeline, listener, name, advanced],
                 [run, *reset_outputs, task_notice], concurrency_id=lane, api_name=False)
