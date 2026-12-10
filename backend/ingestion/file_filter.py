"""Repository file filtering, language counting, dependency parsing, and entry-point detection."""

from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path

SKIP_DIRS = {
    ".git",
    "node_modules",
    "dist",
    "build",
    "venv",
    ".venv",
    "__pycache__",
}

LOCKFILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "uv.lock",
    "cargo.lock",
    "go.sum",
    "composer.lock",
    "gemfile.lock",
}

ALLOWED_EXTENSIONS = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".go": "Go",
    ".md": "Markdown",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".txt": "Text",
}

ENTRY_POINT_NAMES = {"main.py", "app.py", "index.js", "server.js"}
MAX_FILE_BYTES = 200 * 1024  # ~200 KB


def _is_env_file(filename: str) -> bool:
    lower = filename.lower()
    return lower == ".env" or lower.startswith(".env.")


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _should_keep_file(path: Path, max_file_bytes: int = MAX_FILE_BYTES) -> bool:
    name = path.name
    lower_name = name.lower()
    if lower_name in LOCKFILES or _is_env_file(name):
        return False

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False

    try:
        if path.stat().st_size > max_file_bytes:
            return False
        with open(path, "rb") as fh:
            sample = fh.read(8192)
    except OSError:
        return False

    return not _is_binary_bytes(sample)


def _insert_tree_path(tree: dict, rel_parts: tuple[str, ...]) -> None:
    node = tree
    for part in rel_parts[:-1]:
        children = node.setdefault("children", {})
        if part not in children:
            children[part] = {"name": part, "type": "dir", "children": {}}
        node = children[part]
    leaf = rel_parts[-1]
    node.setdefault("children", {})[leaf] = {"name": leaf, "type": "file"}


def _finalize_tree(node: dict) -> dict:
    if node["type"] == "file":
        return node
    children_map = node.get("children", {})
    sorted_children = sorted(
        children_map.values(),
        key=lambda item: (0 if item["type"] == "dir" else 1, item["name"].lower()),
    )
    return {
        "name": node["name"],
        "type": "dir",
        "children": [_finalize_tree(child) for child in sorted_children],
    }


def _parse_requirements_txt(path: Path) -> list[str]:
    deps: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return deps

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "--")):
            continue
        deps.append(line)
    return deps


def _parse_pyproject_toml(path: Path) -> list[str]:
    deps: list[str] = []
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return deps

    project = data.get("project", {})
    if isinstance(project, dict):
        for item in project.get("dependencies", []) or []:
            if isinstance(item, str):
                deps.append(item)
        opt = project.get("optional-dependencies", {})
        if isinstance(opt, dict):
            for group_items in opt.values():
                if isinstance(group_items, list):
                    deps.extend(item for item in group_items if isinstance(item, str))

    poetry_deps = data.get("tool", {}).get("poetry", {}).get("dependencies", {})
    if isinstance(poetry_deps, dict):
        for name, spec in poetry_deps.items():
            if name.lower() == "python":
                continue
            deps.append(f"{name} {spec}" if isinstance(spec, str) else str(name))

    return deps


def _parse_package_json(path: Path) -> list[str]:
    deps: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return deps

    if not isinstance(data, dict):
        return deps

    for section in ("dependencies", "devDependencies"):
        mapping = data.get(section, {})
        if isinstance(mapping, dict):
            for name, version in mapping.items():
                deps.append(f"{name}@{version}")
    return deps


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = re.sub(r"\s+", " ", item.strip())
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def analyze_repository_files(
    repo_root: Path | str,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> dict:
    """Scan ``repo_root`` and return file tree, kept files, language lines, deps, and entry points."""
    root = Path(repo_root)
    raw_tree = {"name": root.name, "type": "dir", "children": {}}
    kept_files: list[str] = []
    languages: dict[str, int] = {}
    entry_points: list[str] = []
    python_deps: list[str] = []
    js_deps: list[str] = []

    for current_dir, dir_names, file_names in os.walk(root):
        dir_names[:] = sorted(
            d for d in dir_names if d not in SKIP_DIRS and not d.startswith(".git")
        )
        current_path = Path(current_dir)
        for file_name in sorted(file_names):
            full_path = current_path / file_name
            if full_path.is_symlink() or not _should_keep_file(full_path, max_file_bytes):
                continue

            rel_path = full_path.relative_to(root)
            rel_posix = rel_path.as_posix()
            kept_files.append(rel_posix)
            _insert_tree_path(raw_tree, rel_path.parts)

            lang = ALLOWED_EXTENSIONS[full_path.suffix.lower()]
            try:
                text = full_path.read_text(encoding="utf-8", errors="replace")
                line_count = len(text.splitlines())
            except OSError:
                line_count = 0
            languages[lang] = languages.get(lang, 0) + line_count

            lower_name = file_name.lower()
            if lower_name in ENTRY_POINT_NAMES:
                entry_points.append(rel_posix)

            # Dependency manifests are read from the repo root only, so files in
            # examples/, docs/ or tests/ do not leak into the project's dependencies.
            if rel_path.parent == Path("."):
                if lower_name == "requirements.txt":
                    python_deps.extend(_parse_requirements_txt(full_path))
                elif lower_name == "pyproject.toml":
                    python_deps.extend(_parse_pyproject_toml(full_path))
                elif lower_name == "package.json":
                    js_deps.extend(_parse_package_json(full_path))

    dependencies = {}
    deduped_py = _dedupe_preserve_order(python_deps)
    deduped_js = _dedupe_preserve_order(js_deps)
    if deduped_py:
        dependencies["python"] = deduped_py
    if deduped_js:
        dependencies["javascript"] = deduped_js

    return {
        "file_tree": _finalize_tree(raw_tree),
        "files": kept_files,
        "file_count": len(kept_files),
        "languages": dict(sorted(languages.items(), key=lambda kv: kv[1], reverse=True)),
        "dependencies": dependencies,
        "entry_points": sorted(entry_points),
    }