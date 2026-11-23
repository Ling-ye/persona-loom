"""The local Gradio workbench and its role tabs."""

from .contracts import default_home
from .role_ui import render_role
from .service import Workbench
from .version_tree import TREE_JS, WORKBENCH_CSS


def build(home=None, *, work=None):
    import gradio as gr

    work = work if work is not None else Workbench(home or default_home())
    if work.store.home == default_home() and not work.catalog.versions("isekaijoucho"):
        from .history import import_history

        import_history(work.catalog)

    def guarded(fn):
        def call(*args):
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 - sanitize errors at the UI boundary
                message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
                raise gr.Error(work.redact(message)) from None

        return call

    theme = gr.themes.Default(primary_hue="teal", neutral_hue="slate")
    with gr.Blocks(title="PersonaLoom · 角色工作台", css=WORKBENCH_CSS, js=TREE_JS, theme=theme,
                   fill_width=True, analytics_enabled=False) as demo:
        gr.Markdown("# PersonaLoom")
        revision = gr.State(0)

        @gr.render(inputs=revision)
        def render_roles(_):
            profiles = work.catalog.roles()
            active = work.catalog.view("__workbench__").get("active_role", profiles[0]["id"])

            def remember_tab(role_id):
                def selected(evt: gr.SelectData):
                    if evt.selected:
                        with work.store.db() as db:
                            db.execute("INSERT OR REPLACE INTO role_views VALUES(?,?,?)",
                                       ("__workbench__", "active_role", role_id))

                return selected

            with gr.Tabs(selected=active):
                for profile in profiles:
                    duplicate = sum(p["name"] == profile["name"] for p in profiles) > 1
                    label = profile["name"] + (f" · {profile['world']}" if duplicate else "")
                    with gr.Tab(label, id=profile["id"], key="role-" + profile["id"]) as tab:
                        render_role(gr, work, profile, guarded)
                    tab.select(remember_tab(profile["id"]), inputs=None, outputs=None, api_name=False)

        with gr.Accordion("设置", open=False):
            with gr.Accordion("角色与历史资产", open=False):
                with gr.Row():
                    name = gr.Textbox(label="角色名称")
                    world = gr.Textbox(label="作品／所属世界")
                    add = gr.Button("添加角色")
                migrate = gr.Button("核对并导入本机历史资产")
                receipt = gr.JSON(label="登记结果")

                def register(n, w, rev):
                    return work.catalog.resolve_role(n, w, create=True), rev + 1

                def migrate_history(rev):
                    from .history import import_history

                    return import_history(work.catalog), rev + 1

                add.click(guarded(register), [name, world, revision], [receipt, revision], api_name="register_role")
                migrate.click(guarded(migrate_history), revision, [receipt, revision], api_name="import_history")
            with gr.Accordion("本地凭证", open=False):
                key = gr.Textbox(label="OpenAI API Key", type="password")
                token = gr.Textbox(label="Hugging Face 写入 Token", type="password")
                gr.Markdown(f"凭证文件 `{work.settings.path}`")
                saved = gr.Textbox(value=work.credential_status, label="凭证状态", interactive=False)
                save = gr.Button("保存本地凭证")
                save.click(guarded(lambda a, t: (work.credentials(a, t), "", "")),
                           [key, token], [saved, key, token], api_name=False)
    return demo
