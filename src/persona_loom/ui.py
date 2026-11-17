"""Small local Gradio panel; every action goes through the durable service."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from persona_data.loom.store import file_hash, read_rows
from .contracts import STAGE_NAMES, STAGES, default_home
from .review_summary import review_summary
from .service import Workbench


def build(home=None):
    import gradio as gr
    work = Workbench(home or default_home())

    def guarded(fn):
        def call(*args):
            try:
                return fn(*args)
            except Exception as exc:
                message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
                raise gr.Error(work.redact(message)) from None
        return call

    def choices():
        return [(f"{r['id'][:8]} · {STAGE_NAMES[STAGES[r['stage']]]} · {r['status']}", r["id"]) for r in work.store.list()]

    def inspect(run_id):
        if not run_id:
            return "选择或创建一个任务。", {}, "", [], "", "", "", "", {}, "", "尚无审核记录。", []
        work.store.recover()
        row = work.store.get(run_id)
        root = work.store.directory(run_id)
        current = row["results"].get(row["stage_name"], {})
        fingerprint = current.get("fingerprint", "")
        labels = []
        for i, stage in enumerate(STAGES):
            color = "#0f766e" if i < row["stage"] else "#2563eb" if i == row["stage"] else "#94a3b8"
            labels.append(f'<span style="display:inline-block;margin:4px 6px 4px 0;padding:7px 10px;border-radius:8px;background:{color};color:white">{i+1}. {STAGE_NAMES[stage]}</span>')
        header = "".join(labels) + f"<p>状态：{html.escape(row['status'])} · {html.escape(run_id[:8])}</p>"
        header += "<p>" + html.escape(work.estimate(run_id)) + "</p>"
        if row["reused_stages"]:
            reused = "、".join(STAGE_NAMES[s] for s in STAGES if s in row["reused_stages"])
            header += "<p>已复用产物：" + html.escape(reused) + "</p>"
        if row["error"]:
            header += "<p>" + html.escape(work.redact(row["error"])) + "</p>"
        documents, research = [], {}
        if (root / "research.json").exists():
            research = json.loads((root / "research.json").read_text())
            documents = [[d["title"],d["url"], d["text_sha256"][:12]] for d in research["documents"]]
        samples_file = root / ("dialogues.jsonl" if (root / "dialogues.jsonl").exists() else "pilot.jsonl")
        samples = ""
        if samples_file.exists():
            for record in read_rows(samples_file):
                samples += f"\n【{record['plan']['id']} / {record['plan']['split']}】\n"
                samples += "\n".join(m["role"] + ": " + m["content"] for m in record["messages"]) + "\n"
                samples += "审核：" + json.dumps(record.get("reviews", []), ensure_ascii=False) + "\n"
        logs = ""
        trained = work.store.artifact_directory(row, "train")
        for path in (root / "worker.log", trained / "training.log"):
            if path.exists():
                with path.open("rb") as stream:
                    stream.seek(max(0,path.stat().st_size-12000))
                    logs += stream.read().decode("utf-8",errors="replace")
        logs = work.redact(logs)
        native = ""
        prepared = work.store.artifact_directory(row, "prepare")
        if (prepared / "preparation.json").exists():
            config = json.loads((prepared / "preparation.json").read_text())
            native = Path(config["native_yaml"]).read_text()
        identity = (root / "identity.json").read_text() if (root / "identity.json").exists() else ""
        answers = ""
        for split in ("development", "heldout"):
            path = root / f"result-{split}/responses.jsonl"
            if path.exists():
                answers += f"\n【{split}】\n" + path.read_text()
        audit = review_summary(root)
        audit_text = (f"已接纳 **{audit['accepted']}** 段 · 候选拒收 **{audit['rejected']}** 次 · "
                      f"审核回执校验失败 **{audit['protocol_failures']}** 次（含重试）")
        rows = [[split, kind, work.redact(reason), count] for split, kind, reason, count in audit["reasons"]]
        return (header, current.get("result", {}).get("summary", {}), fingerprint, documents, samples,
                logs, native, identity, research, answers, audit_text, rows)

    css = ".gradio-container {max-width:1180px!important} .loom-hero{padding:22px 26px;background:#102c36;color:#f2faf8;border-radius:16px;margin-bottom:16px}.loom-hero h1{color:#f2faf8;margin:0 0 8px}.loom-hero p{color:#c4dddb;margin:0}.primary{font-weight:600}"
    with gr.Blocks(title="PersonaLoom · 织语", css=css, analytics_enabled=False) as demo:
        gr.HTML('<div class="loom-hero"><h1>PersonaLoom · 织语</h1><p>从角色资料到你的 LoRA。逐步确认，让每次训练都有依据。</p></div>')
        with gr.Tab("新建任务"):
            with gr.Row():
                character = gr.Textbox(label="目标角色", placeholder="例如：ヰ世界情緒")
                world = gr.Textbox(label="作品／所属世界（可选）")
            model = gr.Textbox(label="底座模型", placeholder="Hugging Face 模型 ID，或 Linux／WSL 内的本地模型目录")
            sources = gr.Textbox(label="参考链接或本地目录（可选，每行一个）", lines=3)
            uploads = gr.File(label="或上传资料文件", file_count="multiple", file_types=[".txt",".md",".pdf",".jsonl",".srt",".vtt"], type="filepath")
            online = gr.Checkbox(label="联网补充资料", value=True)
            with gr.Row():
                teacher = gr.Textbox(label="生成与审核 API 模型", placeholder="填写你的 OpenAI API 可用模型名")
                search = gr.Textbox(label="检索 API 模型", placeholder="支持 web_search 的 API 模型；留空沿用左侧")
            with gr.Accordion("高级设置", open=False):
                with gr.Row():
                    train_count = gr.Number(label="训练对话数", value=200, precision=0)
                    validation_count = gr.Number(label="验证对话数", value=40, precision=0)
                    pilot_count = gr.Number(label="试样对话数", value=12, precision=0)
                with gr.Row():
                    rounds = gr.Number(label="检索轮数上限", value=2, precision=0)
                    pages = gr.Number(label="候选页面上限", value=40, precision=0)
                    cutoff_len = gr.Number(label="上下文长度", value=4096, precision=0)
                with gr.Row():
                    request_limit = gr.Number(label="本轮 API 调用上限", value=10000, precision=0)
                    token_limit = gr.Number(label="本轮 token 上限（含未结算预留）", value=20000000, precision=0)
                template = gr.Textbox(label="Factory 聊天模板（留空自动识别）")
                cutoff = gr.Textbox(label="剧情截止范围", value="以确认的资料范围为准")
                factory = gr.Textbox(label="LLaMA-Factory 目录（留空使用相邻安装）")
                training_python = gr.Textbox(label="训练 Python 路径（可选）")
            create = gr.Button("创建任务", variant="primary")
            created = gr.Textbox(label="任务 ID", interactive=False)
            gr.Markdown("创建后前往“当前任务”开始。每个阶段完成都会停下等待确认；API 预算上限不是费用报价。")
        with gr.Tab("当前任务"):
            with gr.Row():
                run = gr.Dropdown(label="任务", choices=choices(), scale=5)
                refresh_list = gr.Button("刷新任务列表", scale=1)
            header = gr.HTML("选择或创建一个任务。")
            with gr.Row():
                start = gr.Button("开始／恢复当前阶段", variant="primary")
                refresh = gr.Button("刷新进度")
                approval = gr.Button("确认当前阶段")
                cancel = gr.Button("取消运行")
            fingerprint = gr.Textbox(visible=False)
            notice = gr.Textbox(label="操作提示", interactive=False)
            summary = gr.JSON(label="当前阶段结果")
            with gr.Accordion("角色候选", open=False):
                identities = gr.Textbox(label="候选信息", lines=8, interactive=False)
                candidate_index = gr.Number(label="选择候选序号（从 0 开始）", value=0, precision=0)
                choose = gr.Button("选择角色并更新确认内容")
            with gr.Accordion("来源与样本审阅", open=True):
                documents = gr.Dataframe(headers=["标题","来源","内容指纹"], interactive=False, wrap=True)
                audit_totals = gr.Markdown("尚无审核记录。")
                audit_reasons = gr.Dataframe(headers=["数据分区", "记录类型", "原因", "次数"],
                                             datatype=["str", "str", "str", "number"], interactive=False, wrap=True)
                samples = gr.Textbox(label="完整试样／训练对话", lines=15, interactive=False)
            with gr.Accordion("证据跨度、冲突与资料缺口", open=False):
                evidence = gr.JSON(label="冻结的证据包")
            with gr.Accordion("评测原始回答", open=False):
                raw_answers = gr.Textbox(label="逐场实际输入与模型回答", lines=15, interactive=False)
            with gr.Accordion("原生训练配置与日志", open=False):
                yaml_view = gr.Code(label="LLaMA-Factory YAML", language="yaml", interactive=False)
                logs = gr.Textbox(label="最近日志", lines=12, interactive=False)
            with gr.Accordion("修改输入并创建新版本", open=False):
                updates = gr.Code(label='修改字段 JSON，例如 {"sources": ["/path/to/new-material"], "max_pages": 60}', language="json", value="{}")
                revise = gr.Button("创建修订任务")
            timer = gr.Timer(3)
        with gr.Tab("聊天试用"):
            gr.Markdown("使用“当前任务”选中的已训练模型。空 system、无预设历史；训练占用显卡时请稍后再试。")
            chatbot = gr.Chatbot(type="messages", label="角色对话", height=420)
            message = gr.Textbox(label="消息")
            send = gr.Button("发送", variant="primary")
            clear = gr.Button("新会话")
            accepted = gr.Checkbox(label="我接受这轮模型的角色效果", value=False)
            record_acceptance = gr.Button("记录本轮试用结论")
            acceptance_notice = gr.Textbox(label="试用结论", interactive=False)
        with gr.Tab("发布 LoRA"):
            gr.Markdown("使用当前选中任务的发布包。先填写目标并生成预览，再到“当前任务”确认并启动上传。")
            repo = gr.Textbox(label="Hugging Face 仓库", placeholder="用户名／模型名")
            version = gr.Textbox(label="版本", placeholder="v1")
            private = gr.Checkbox(label="私有仓库", value=True)
            publication = gr.Button("生成发布预览", variant="primary")
            publication_notice = gr.Textbox(label="结果", interactive=False)
        with gr.Tab("历史模型"):
            gr.Markdown("旧模型与报告按原始结论展示；导入历史不等于重新通过质量验收。")
            history = gr.JSON(value=work.history(), label="已有资产")
            reload_history = gr.Button("刷新历史")
        with gr.Tab("本地设置"):
            key = gr.Textbox(label="OpenAI API Key", type="password")
            hf = gr.Textbox(label="Hugging Face 写入 Token（发布时需要）", type="password")
            gr.Markdown(f"本地配置文件：\n\n`{work.settings.path}`")
            with gr.Row():
                save = gr.Button("保存到本地配置", variant="primary")
                reload_settings = gr.Button("刷新配置状态")
            saved = gr.Textbox(value=work.credential_status, label="凭证状态", interactive=False)
            gr.Markdown("网页保存后会更新本地文件；留空保留原值。启动和运行任务时优先读文件，"
                        "文件中留空的项使用环境变量。已保存的密钥不会回填到网页。")

        outputs = [header, summary, fingerprint, documents, samples, logs, yaml_view, identities,
                   evidence, raw_answers, audit_totals, audit_reasons]
        def create_run(*values):
            (name, setting, base, refs, files, web, teacher_model, search_model, ntrain, nval, npilot,
             nrounds, npages, ncutoff, nrequests, ntokens, templ, timeline, factory_path, python_path) = values
            refs = [s.strip() for s in refs.splitlines() if s.strip()]
            for upload in files or []:
                source = Path(upload)
                dest = work.store.home / "imports" / (file_hash(source) + source.suffix.lower())
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(source,dest)
                refs.append(str(dest))
            ident = work.create({"character":name.strip(),"world":setting.strip(),"model":base.strip(),"sources":refs,
                "supplement_web":web,"teacher_model":teacher_model.strip(),"search_model":search_model.strip() or teacher_model.strip(),
                "train_count":int(ntrain),"validation_count":int(nval),"pilot_count":int(npilot),"search_rounds":int(nrounds),
                "max_pages":int(npages),"cutoff_len":int(ncutoff),"request_limit":int(nrequests),"token_limit":int(ntokens),
                "template":templ.strip(),"canon_cutoff":timeline,"factory_root":factory_path.strip(),"training_python":python_path.strip()})
            return ident, gr.update(choices=choices(), value=ident)
        create.click(guarded(create_run), [character,world,model,sources,uploads,online,teacher,search,train_count,
            validation_count,pilot_count,rounds,pages,cutoff_len,request_limit,token_limit,template,cutoff,factory,training_python], [created,run])
        refresh_list.click(lambda: gr.update(choices=choices()), outputs=run)
        run.change(guarded(inspect),run,outputs)
        refresh.click(guarded(inspect),run,outputs)
        timer.tick(guarded(inspect),run,outputs, show_progress="hidden")
        start.click(guarded(lambda ident: (work.start(ident), "已启动当前阶段；可关闭浏览器，后台任务会继续。")[-1]),run,notice)
        cancel.click(guarded(work.cancel),run,notice)
        approval.click(guarded(lambda ident,fp: (work.approve(ident,fp), "已确认。查看下一阶段后点击开始。")[-1]),[run,fingerprint],notice)
        choose.click(guarded(lambda ident,index: (work.choose_character(ident,index), "角色已选择，请刷新查看。")[-1]),[run,candidate_index],notice)
        def revise_task(ident, raw):
            child = work.revise(ident, json.loads(raw))
            row = work.store.get(child)
            stage_name = STAGE_NAMES[row["stage_name"]]
            action = f"等待确认「{stage_name}」" if row["status"] == "awaiting_approval" else f"从「{stage_name}」开始"
            return f"已创建修订任务 {child[:8]}，{action}。", gr.update(choices=choices(), value=child)

        revise.click(guarded(revise_task), [run, updates], [notice, run])
        publication.click(guarded(lambda ident,repo_id,ver,visibility: (work.set_publication(ident,{"repo_id":repo_id,"version":ver,"private":visibility}),
            "发布目标已加入确认内容。请在当前任务查看并确认，再启动上传。")[-1]),[run,repo,version,private],publication_notice)
        save.click(guarded(lambda api_key,token: (work.credentials(api_key,token),"", "")),[key,hf],[saved,key,hf],
                   api_name=False)
        reload_settings.click(work.credential_status, outputs=saved, api_name=False)
        reload_history.click(work.history,outputs=history)
        def chat(text,history,ident):
            if not ident or not text.strip():
                raise ValueError("请选择已训练的任务并输入消息。")
            history = history or []
            actual = [{"role":m["role"],"content":m["content"]} for m in history] + [{"role":"user","content":text}]
            answer = work.chat(ident,actual)
            return actual + [{"role":"assistant","content":answer}], ""
        send.click(guarded(chat),[message,chatbot,run],[chatbot,message])
        clear.click(lambda: [],outputs=chatbot)
        record_acceptance.click(guarded(lambda ident,value: (work.accept_quality(ident,value),
            "已记录，请刷新当前任务查看更新后的确认内容。")[-1]),[run,accepted],acceptance_notice)
    return demo
