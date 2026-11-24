"""Gradio hosts the role workbench. Its three views use the local role API."""

from pathlib import Path

WEB = Path(__file__).parent / "web"


def build(home=None, *, work=None):
    import gradio as gr

    with gr.Blocks(
        title="PersonaLoom · 角色工作台",
        theme=gr.themes.Base(),
        css=(WEB / "workbench.css").read_text(encoding="utf-8"),
        js="() => { import('/workbench-assets/app.js').then(m => m.mount()); }",
        fill_width=True,
        analytics_enabled=False,
    ) as demo:
        gr.HTML(
            '<main class="pl-app" id="persona-workbench" aria-label="PersonaLoom 角色工作台">'
            '<p role="status">正在读取角色工作台…</p></main>'
        )
    return demo
