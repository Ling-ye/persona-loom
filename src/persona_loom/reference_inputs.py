"""The same one-source-per-row editor for role registration and training."""

import json
from html import escape

from .contracts import normalize_reference_sources


def reference_values(sources=()):
    sources = list(sources)
    rows = "".join(
        '<input class="pl-reference-row" type="text" autocomplete="off" '
        f'aria-label="参考资料 {index}" placeholder="链接、本地文件或目录" value="{escape(source)}">'
        for index, source in enumerate(sources or [""], 1)
    )
    markup = (
        '<fieldset class="pl-reference-fields"><legend>参考资料</legend>'
        f'<div class="pl-reference-list">{rows}</div>'
        '<button class="pl-reference-add" type="button" aria-label="添加一条参考资料" '
        'title="添加一条参考资料">＋</button></fieldset>'
    )
    return markup, json.dumps(sources, ensure_ascii=False)


def reference_editor(gr, key):
    markup, value = reference_values()
    with gr.Column(elem_classes=["pl-reference-editor"]):
        fields = gr.HTML(markup, key=(key, "fields"))
        sources = gr.Textbox(value=value, show_label=False, interactive=True, key=(key, "sources"),
                             elem_classes=["pl-reference-value"])
    return fields, sources


def parse_reference_inputs(value):
    try:
        rows = json.loads(value or "[]")
    except (json.JSONDecodeError, TypeError):
        rows = None
    if isinstance(rows, list):
        return normalize_reference_sources(rows)
    raise ValueError("参考资料格式不正确，请逐条填写。")


REFERENCE_JS = """
() => {
    const root = document.querySelector("gradio-app")?.shadowRoot || document;
    if (root.__personaReferenceEditor) return;
    root.__personaReferenceEditor = true;

    function sync(editor) {
        const field = editor.querySelector(".pl-reference-value input, .pl-reference-value textarea");
        if (!field) return;
        const inputs = editor.querySelectorAll(".pl-reference-row");
        field.value = JSON.stringify(Array.from(inputs, input => input.value));
        field.dispatchEvent(new Event("input", { bubbles: true }));
    }

    root.addEventListener("click", event => {
        const button = event.target.closest?.(".pl-reference-add");
        if (!button) return;
        const editor = button.closest(".pl-reference-editor");
        const list = editor.querySelector(".pl-reference-list");
        const input = list.firstElementChild.cloneNode(false);
        input.removeAttribute("value");
        input.value = "";
        input.setAttribute("aria-label", "参考资料 " + (list.children.length + 1));
        list.append(input);
        input.focus();
        sync(editor);
    });

    root.addEventListener("input", event => {
        const input = event.target;
        if (!input.matches?.(".pl-reference-row")) return;
        input.setCustomValidity("");
        sync(input.closest(".pl-reference-editor"));
    });

    root.addEventListener("paste", event => {
        const input = event.target;
        if (!input.matches?.(".pl-reference-row")) return;
        if (!/[\\r\\n]/.test(event.clipboardData?.getData("text/plain")?.trim() || "")) return;
        event.preventDefault();
        input.setCustomValidity("每行只填写一条参考资料。点击加号添加下一条。");
        input.reportValidity();
    });
}
"""

REFERENCE_CSS = """
.pl-reference-value { display: none !important; }
.pl-reference-fields { border: 0; margin: 0; padding: 0; min-width: 0; }
.pl-reference-fields legend { padding: 0; margin-bottom: 8px; font-size: var(--text-sm); }
.pl-reference-list { display: grid; gap: 8px; }
.pl-reference-row {
    width: 100%; min-height: 40px; padding: 8px 12px; border-radius: 6px;
    border: 1px solid var(--border-color-primary);
    color: var(--body-text-color); background: var(--input-background-fill);
}
.pl-reference-add {
    min-width: 38px; height: 36px; margin-top: 8px; border-radius: 6px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary); color: var(--body-text-color);
    cursor: pointer; font-size: 1.2rem;
}
.pl-reference-row:focus-visible, .pl-reference-add:focus-visible {
    outline: 2px solid var(--primary-500); outline-offset: 1px;
}
"""
