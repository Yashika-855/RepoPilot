"""Pure helpers for the Streamlit page. No Streamlit calls here, so they can be tested."""

import re
from collections import Counter
from urllib.parse import quote

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

MAX_TREE_LINES = 400
MAX_GRAPH_NODES = 150


def github_link(repo: dict, ref: dict) -> str:
    path = quote(ref["file_path"], safe="/")
    return (f"https://github.com/{repo['owner']}/{repo['repo']}/blob/{repo['sha']}/{path}"
            f"#L{ref['start_line']}-L{ref['end_line']}")


def code_html(code: str, language: str | None = None, start_line: int = 1) -> str:
    """Syntax-highlighted code whose line numbers start at the real line in the file."""
    try:
        lexer = get_lexer_by_name(language or "text")
    except ClassNotFound:
        lexer = get_lexer_by_name("text")
    formatter = HtmlFormatter(linenos="table", linenostart=max(int(start_line), 1),
                              noclasses=True, style="monokai")
    body = highlight(code, lexer, formatter)
    # The default line-number colour is inherited from the page and disappears on the dark background.
    body = body.replace("color: inherit; background-color: transparent;", "color: #8f908a; background-color: transparent;")
    # Give the number column and the code column the same line height, or the numbers drift out of line.
    body = re.sub(r"<pre[^>]*>", '<pre style="line-height:1.5;margin:0;">', body)
    return '<div style="overflow-x:auto;font-size:0.85rem;border-radius:6px;">' + body + "</div>"


def tree_lines(tree: dict, limit: int = MAX_TREE_LINES) -> list[str]:
    lines = [tree["name"] + "/"]

    def walk(node: dict, prefix: str) -> None:
        kids = node.get("children", [])
        for i, kid in enumerate(kids):
            last = i == len(kids) - 1
            is_dir = kid["type"] == "dir"
            lines.append(f"{prefix}{'└── ' if last else '├── '}{kid['name']}{'/' if is_dir else ''}")
            if is_dir:
                walk(kid, prefix + ("    " if last else "│   "))

    walk(tree, "")
    if len(lines) > limit:
        extra = len(lines) - limit
        lines = lines[:limit] + [f"... {extra} more"]
    return lines


def _safe(text: str) -> str:
    """File names come from the analysed repository. Keep markup characters out of the page."""
    return re.sub(r"[<>&\"'`\\]", "_", text)


def graph_html(edges: list[list[str]], height: int = 600, max_nodes: int = MAX_GRAPH_NODES):
    """Return (html, nodes_shown, nodes_total) for an interactive import graph."""
    from pyvis.network import Network  # imported here: it is slow to import and only this tab needs it

    degree = Counter()
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    keep = {name for name, _ in degree.most_common(max_nodes)}
    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor="#0e1117",
                  font_color="#fafafa", cdn_resources="in_line")
    for name in sorted(keep):
        net.add_node(_safe(name), label=_safe(name.rsplit("/", 1)[-1]), title=_safe(name),
                     value=degree[name])
    for a, b in edges:
        if a in keep and b in keep:
            net.add_edge(_safe(a), _safe(b))
    html = net.generate_html(notebook=False)
    # A graph drawn while its tab is hidden has no size. Redraw and fit it whenever the frame is resized.
    refit = ("<script>function refit(){if(typeof network!=='undefined'){"
             f"network.setSize('100%','{height}px');"
             "network.redraw();network.fit();}}window.addEventListener('resize',refit);"
             "new ResizeObserver(refit).observe(document.body);</script>")
    html = html.replace("</body>", refit + "</body>", 1) if "</body>" in html else html + refit
    return html, len(keep), len(degree)
