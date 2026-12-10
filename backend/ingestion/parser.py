"""Split source files into chunks with exact file and line data."""

from __future__ import annotations

from pathlib import Path

from tree_sitter import Parser

from backend.retrieval.code_graph import EXT_LANG, LANGS, extract_imports

FUNCS = {"function_definition", "function_declaration",
         "generator_function_declaration", "method_definition"}
CLASSES = {"class_definition", "class_declaration"}
WINDOW = 60
OVERLAP = 10
MAX_LINES = 150
OTHER_LANGUAGES = {
    ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".go": "go",
    ".md": "markdown", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".txt": "text",
}


def extract_symbols(source: bytes, language: str) -> list[dict]:
    tree = Parser(LANGS[language]).parse(source)
    out: list[dict] = []

    def add(node, name, kind):
        parent = node.parent
        if parent and parent.type in ("decorated_definition", "export_statement"):
            node = parent
        out.append({
            "symbol_name": name, "symbol_type": kind,
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "code": source[node.start_byte:node.end_byte].decode("utf-8", "replace"),
        })

    def walk(node, cls=None):
        name = node.child_by_field_name("name")
        if node.type in CLASSES and name:
            cls = name.text.decode()
            add(node, cls, "class")
        elif node.type in FUNCS and name:
            full = name.text.decode()
            add(node, f"{cls}.{full}" if cls else full, "method" if cls else "function")
            cls = None
        elif node.type == "variable_declarator" and name:
            value = node.child_by_field_name("value")
            if value and value.type in ("arrow_function", "function_expression"):
                add(node.parent, name.text.decode(), "function")
        for child in node.children:
            walk(child, cls)

    walk(tree.root_node)
    return out


def _windows(start: int, end: int, size: int, overlap: int):
    """Yield 1-based inclusive line ranges covering start..end."""
    while True:
        stop = min(start + size - 1, end)
        yield start, stop
        if stop == end:
            return
        start = stop - overlap + 1


def chunk_file(path: Path | str, rel_path: str) -> list[dict]:
    source = Path(path).read_bytes()
    # Split on "\n" only, which is how Tree-sitter counts lines.
    lines = source.decode("utf-8", "replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not any(line.strip() for line in lines):
        return []

    suffix = Path(rel_path).suffix.lower()
    language = EXT_LANG.get(suffix) or OTHER_LANGUAGES.get(suffix, "text")
    symbols, imports = [], ""
    if suffix in EXT_LANG:
        symbols = extract_symbols(source, language)
        imports = ",".join(dict.fromkeys(m for m, _ in extract_imports(source, language)))

    chunks: list[dict] = []
    seen: set[str] = set()

    def emit(name: str, kind: str, start: int, end: int) -> None:
        code = "\n".join(lines[start - 1:end])
        if not code.strip():
            return
        chunk_id = f"{rel_path}::{name}:{start}"
        while chunk_id in seen:
            chunk_id += "+"
        seen.add(chunk_id)
        chunks.append({
            "id": chunk_id, "file_path": rel_path,
            "start_line": start, "end_line": end,
            "symbol_name": name, "symbol_type": kind,
            "language": language, "code": code, "imports": imports,
        })

    covered: set[int] = set()
    for sym in symbols:
        start, end = sym["start_line"], sym["end_line"]
        covered.update(range(start, end + 1))
        if sym["symbol_type"] == "class" and end - start + 1 > MAX_LINES:
            # Keep only the header; the methods are separate chunks.
            inner = [s["start_line"] for s in symbols
                     if s is not sym and start < s["start_line"] <= end]
            if inner:
                end = min(inner) - 1
        for part_start, part_end in _windows(start, end, MAX_LINES, 0):
            emit(sym["symbol_name"], sym["symbol_type"], part_start, part_end)

    # Whatever no symbol covers (settings, routes, whole files) becomes windows.
    run_start = None
    for number in range(1, len(lines) + 2):
        free = number <= len(lines) and number not in covered
        if free and run_start is None:
            run_start = number
        elif not free and run_start is not None:
            for part_start, part_end in _windows(run_start, number - 1, WINDOW, OVERLAP):
                emit("<module>", "module", part_start, part_end)
            run_start = None
    return chunks
