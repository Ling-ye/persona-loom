"""Short IDs and a clickable forest of recorded model ancestry."""

from collections import defaultdict
from html import escape
from itertools import pairwise
from os.path import commonprefix


def short_ids(versions):
    ids = sorted(v["id"] for v in versions)
    sizes = dict.fromkeys(ids, 8)
    for left, right in pairwise(ids):
        needed = len(commonprefix((left, right))) + 1
        sizes[left] = max(sizes[left], needed)
        sizes[right] = max(sizes[right], needed)
    return {ident: ident[:sizes[ident]] for ident in ids}


def parents_by_id(versions):
    rows = {v["id"]: v for v in versions}
    parents = {}
    for ident, row in rows.items():
        parent = rows.get(row.get("parent"))
        same_scope = parent and (parent["role"], parent["base"]["sha256"]) == (
            row["role"], row["base"]["sha256"]
        )
        parents[ident] = parent["id"] if same_scope else None

    seen = set()
    for root in rows:
        ident = root
        path = {}
        while ident is not None and ident not in seen:
            if ident in path:
                for node in list(path)[path[ident]:]:
                    parents[node] = None
                break
            path[ident] = len(path)
            ident = parents[ident]
        seen.update(path)
    return parents


def render_tree(versions, selected, available):
    if not versions:
        return '<p class="pl-empty-tree">这个底座还没有版本。</p>'
    parents = parents_by_id(versions)
    labels = short_ids(versions)
    children = defaultdict(list)
    for version in versions:
        children[parents[version["id"]]].append(version)

    def branch(nodes, *, root=False):
        result = ['<ul class="pl-version-tree" aria-label="版本树">' if root else "<ul>"]
        for v in nodes:
            ident = v["id"]
            missing = not available(v)
            pressed = "true" if ident == selected else "false"
            title = "模型文件缺失，选择后查看详情" if missing else labels[ident]
            classes = ' class="pl-version-missing"' if missing else ""
            result.append(
                f'<li{classes}><button type="button" data-version="{escape(ident, quote=True)}" '
                f'aria-pressed="{pressed}" title="{escape(title, quote=True)}">{escape(labels[ident])}</button>'
            )
            if children.get(ident):
                result.append(branch(children[ident]))
            result.append("</li>")
        return "".join([*result, "</ul>"])

    return branch(children[None], root=True)


# Gradio's HTML component can render the forest. A native input forwards
# accessible button clicks to the same scoped Gradio callback as other controls.
TREE_JS = """
() => {
    const app = document.querySelector("gradio-app");
    const root = app?.shadowRoot || document;
    if (root.__personaVersionTree) return;
    root.__personaVersionTree = true;
    root.addEventListener("click", (event) => {
        const node = event.target.closest?.(".pl-version-tree button[data-version]");
        if (!node) return;
        const input = node.closest(".pl-version-picker")?.querySelector(".pl-version-input input, .pl-version-input textarea");
        if (!input) return;
        input.value = node.dataset.version;
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
}
"""

WORKBENCH_CSS = """
.gradio-container { width: 100%; max-width: 1240px !important; margin: auto; box-sizing: border-box; }
.gradio-container h1 { font-size: 1.7rem; }
gradio-app footer { display: none !important; }
.pl-model-layout { align-items: flex-start; gap: 24px; }
.pl-version-picker { padding: 4px 0; }
.pl-version-input, .pl-hidden-model-details { display: none !important; }
.pl-version-tree, .pl-version-tree ul { list-style: none; margin: 0; padding: 0; }
.pl-version-scroll { max-height: 411px; overflow: auto; }
.pl-version-tree { padding: 8px 5px 12px; }
.pl-version-tree li { position: relative; padding-block: 3px; list-style: none; }
.pl-version-tree > li + li { margin-top: 7px; }
.pl-version-tree ul { margin-left: 24px; }
.pl-version-tree ul > li::before, .pl-version-tree ul > li::after {
    content: ""; position: absolute; left: -12px; pointer-events: none;
}
.pl-version-tree ul > li::before {
    border-left: 1px solid var(--border-color-primary); top: 0; bottom: 0;
}
.pl-version-tree ul > li:last-child::before { bottom: auto; height: 18px; }
.pl-version-tree ul > li::after {
    border-top: 1px solid var(--border-color-primary); top: 18px; width: 12px;
}
.pl-version-tree button {
    padding: 4px 10px; min-height: 30px; min-width: 88px; border-radius: 6px;
    border: 1px solid var(--border-color-primary); text-align: left;
    font: 500 13px/1.4 "IBM Plex Mono", ui-monospace, monospace;
    background: var(--background-fill-primary); color: var(--body-text-color); cursor: pointer;
}
.pl-version-tree button:hover { border-color: #0d9488; }
.pl-version-tree button[aria-pressed="true"] {
    color: #fff; background: #0f766e; border-color: #0f766e; font-weight: 650;
}
.pl-version-tree .pl-version-missing button { border-style: dashed; opacity: 0.75; }
.pl-version-tree button:focus-visible { outline: 2px solid #14b8a6; outline-offset: 3px; }
.pl-empty-tree { padding: 10px 0; color: var(--body-text-color-subdued); }
.pl-preview-status { min-height: 25px; }
.pl-chat { min-height: 300px; }
.pl-chat-composer button { white-space: nowrap; }
.pl-task-summary p { margin-bottom: 4px; }
.pl-task-summary .pl-task-stage { font-weight: 650; }
.pl-task-phases {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px; margin: 0 0 12px; padding: 0; list-style: none;
}
.pl-task-phases li {
    display: flex; flex-direction: column; gap: 3px; padding: 8px 10px; margin: 0;
    border: 1px solid var(--border-color-primary); border-radius: 6px;
}
.pl-task-phases li[aria-current="step"] {
    border-color: var(--primary-500); background: var(--background-fill-secondary);
    box-shadow: inset 0 3px var(--primary-500);
}
.pl-task-phases li span { color: var(--body-text-color-subdued); font-size: var(--text-sm); }
@media (max-width: 700px) {
    .pl-model-layout { gap: 12px; }
    .pl-version-scroll { max-height: 245px; }
}
"""
