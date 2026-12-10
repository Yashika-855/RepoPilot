from backend.retrieval.code_graph import build_graph, imported_by, imports_of, neighbors


def make(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return build_graph(tmp_path, list(files))


def test_python_imports(tmp_path):
    graph = make(tmp_path, {
        "src/pkg/__init__.py": "",
        "src/pkg/a.py": "import requests\nimport logging\nfrom . import b\nfrom pkg.c import thing\n",
        "src/pkg/b.py": "",
        "src/pkg/c.py": "thing = 1\n",
        "src/pkg/logging.py": "",
    })
    assert imports_of(graph, "src/pkg/a.py") == ["src/pkg/b.py", "src/pkg/c.py"]
    assert imported_by(graph, "src/pkg/b.py") == ["src/pkg/a.py"]
    assert graph.graph["external"] == ["logging", "requests"]


def test_javascript_imports(tmp_path):
    graph = make(tmp_path, {
        "app.js": "import x from './lib';\nconst y = require('./util');\nimport React from 'react';\n",
        "lib/index.js": "",
        "util.js": "",
    })
    assert neighbors(graph, "app.js") == ["lib/index.js", "util.js"]
    assert graph.graph["external"] == ["react"]
