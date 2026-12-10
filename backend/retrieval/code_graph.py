"""Import graph: nodes are source files, an edge A -> B means A imports B."""

from __future__ import annotations

import json
import posixpath
from pathlib import Path

import networkx as nx
import tree_sitter_javascript
import tree_sitter_python
from tree_sitter import Language, Parser

LANGS = {
    "python": Language(tree_sitter_python.language()),
    "javascript": Language(tree_sitter_javascript.language()),
}
EXT_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}
JS_EXTS = (".js", ".jsx", ".mjs", ".cjs")


def extract_imports(source: bytes, language: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return (module, imported_names) pairs found in the syntax tree."""
    out: list[tuple[str, tuple[str, ...]]] = []
    stack = [Parser(LANGS[language]).parse(source).root_node]

    def text(node) -> str:
        return node.text.decode("utf-8", "replace")

    def real_name(node) -> str:
        if node.type == "aliased_import":
            node = node.child_by_field_name("name")
        return text(node)

    while stack:
        node = stack.pop()
        if language == "python":
            if node.type == "import_statement":
                for child in node.children_by_field_name("name"):
                    out.append((real_name(child), ()))
            elif node.type == "import_from_statement":
                module = node.child_by_field_name("module_name")
                names = tuple(real_name(c) for c in node.children_by_field_name("name"))
                out.append((text(module), names))
        else:
            target = None
            if node.type in ("import_statement", "export_statement"):
                target = node.child_by_field_name("source")
            elif node.type == "call_expression":
                func = node.child_by_field_name("function")
                args = node.child_by_field_name("arguments")
                if func and args and text(func) in ("require", "import") and args.named_children:
                    target = args.named_children[0]
            if target is not None and target.type == "string":
                out.append((text(target).strip("'\""), ()))
        stack.extend(reversed(node.children))
    return out


def _python_modules(files: list[str]) -> dict[str, str]:
    """Map dotted module names to files, including src/-style layouts."""
    py_files = [f for f in files if f.endswith(".py")]
    packages = {posixpath.dirname(f) for f in py_files if posixpath.basename(f) == "__init__.py"}
    modules: dict[str, str] = {}
    for path in py_files:
        parts = path[:-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        modules[".".join(parts)] = path
        # Walk up while the folder is a package, to find the importable name.
        folder, name = posixpath.dirname(path), [posixpath.basename(path)[:-3]]
        while folder in packages and folder:
            name.insert(0, posixpath.basename(folder))
            folder = posixpath.dirname(folder)
        if name[-1] == "__init__":
            name = name[:-1]
        if name:
            modules.setdefault(".".join(name), path)
    return modules


def _resolve_python(importer: str, module: str, names, modules, files: set[str]) -> list[str]:
    dots = len(module) - len(module.lstrip("."))
    rest = module[dots:]
    found: list[str] = []

    def lookup(dotted: str) -> str | None:
        if dots:
            base = posixpath.dirname(importer)
            for _ in range(dots - 1):
                base = posixpath.dirname(base)
            path = posixpath.join(base, *dotted.split(".")) if dotted else base
            for candidate in (f"{path}.py", posixpath.join(path, "__init__.py")):
                if candidate in files:
                    return candidate
            return None
        if dotted in modules:
            return modules[dotted]
        # A script outside any package can import its neighbours directly.
        folder = posixpath.dirname(importer)
        if posixpath.join(folder, "__init__.py") not in files:
            candidate = posixpath.join(folder, *dotted.split(".")) + ".py"
            if candidate in files:
                return candidate
        return None

    # "from pkg import mod" points at pkg/mod.py; "from mod import func" at mod.py.
    for name in names:
        hit = lookup(f"{rest}.{name}" if rest else name)
        if hit:
            found.append(hit)
    if not names or len(found) < len(names):
        hit = lookup(rest)
        if hit:
            found.append(hit)
    return found


def _resolve_javascript(importer: str, module: str, files: set[str]) -> list[str]:
    base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), module))
    candidates = [base] + [base + ext for ext in JS_EXTS]
    candidates += [posixpath.normpath(posixpath.join(base, "index" + ext)) for ext in JS_EXTS]
    return [c for c in candidates if c in files][:1]


def build_graph(repo_root: Path | str, files: list[str]) -> nx.DiGraph:
    root = Path(repo_root)
    file_set = set(files)
    modules = _python_modules(files)
    graph = nx.DiGraph()
    external: set[str] = set()

    for path in files:
        language = EXT_LANG.get(Path(path).suffix.lower())
        if not language:
            continue
        graph.add_node(path)
        for module, names in extract_imports((root / path).read_bytes(), language):
            if language == "python":
                targets = _resolve_python(path, module, names, modules, file_set)
                local = module.startswith(".")
                package = module.split(".")[0]
            else:
                local = module.startswith(".")
                targets = _resolve_javascript(path, module, file_set) if local else []
                parts = module.split("/")
                package = "/".join(parts[:2]) if module.startswith("@") else parts[0]
            for target in targets:
                if target != path:
                    graph.add_edge(path, target)
            if not targets and not local:
                external.add(package)

    graph.graph["external"] = sorted(external)
    return graph


def imports_of(graph: nx.DiGraph, path: str) -> list[str]:
    return sorted(graph.successors(path)) if path in graph else []


def imported_by(graph: nx.DiGraph, path: str) -> list[str]:
    return sorted(graph.predecessors(path)) if path in graph else []


def neighbors(graph: nx.DiGraph, path: str) -> list[str]:
    return sorted(set(imports_of(graph, path)) | set(imported_by(graph, path)))


def save_graph(graph: nx.DiGraph, path: Path | str) -> None:
    Path(path).write_text(json.dumps(nx.node_link_data(graph)), encoding="utf-8")


def load_graph(path: Path | str) -> nx.DiGraph:
    return nx.node_link_graph(json.loads(Path(path).read_text(encoding="utf-8")))
