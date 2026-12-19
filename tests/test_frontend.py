import sys
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
sys.path.insert(0, str(FRONTEND))
import helpers  # noqa: E402

REPO = {"owner": "octo-cat", "repo": "my_repo", "sha": "abc1234def"}


def test_code_html_starts_at_the_real_line_number():
    html = helpers.code_html("x = 1\nif x:\n    pass", "python", 571)
    numbers = html.split('class="code"')[0]  # the line-number column
    assert ">571<" in numbers and ">572<" in numbers and ">573<" in numbers and ">1<" not in numbers


def test_code_html_survives_unknown_languages_and_escapes_markup():
    html = helpers.code_html("<script>alert(1)</script>", "no-such-language", 1)
    assert "<script>" not in html and "&lt;" in html


def test_github_link():
    ref = {"file_path": "src/a b.py", "start_line": 3, "end_line": 9}
    assert helpers.github_link(REPO, ref) == "https://github.com/octo-cat/my_repo/blob/abc1234def/src/a%20b.py#L3-L9"


def test_tree_lines_and_limit():
    tree = {"name": "r", "type": "dir", "children": [
        {"name": "src", "type": "dir", "children": [{"name": "a.py", "type": "file"}]},
        {"name": "x.md", "type": "file"}]}
    assert helpers.tree_lines(tree) == ["r/", "├── src/", "│   └── a.py", "└── x.md"]
    big = {"name": "r", "type": "dir", "children": [{"name": f"f{i}", "type": "file"} for i in range(10)]}
    short = helpers.tree_lines(big, limit=4)
    assert len(short) == 5 and short[-1] == "... 7 more"


def test_graph_html_caps_nodes_and_neutralises_file_names():
    edges = [["hub.py", f"f{i}.py"] for i in range(20)] + [["x.py", "</script><b>.py"]]
    html, shown, total = helpers.graph_html(edges, max_nodes=5)
    assert shown == 5 and total == 23
    assert "</script><b>" not in html


class Reply:
    ok = True

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


REF = {"file_path": "app.py", "start_line": 3, "end_line": 9}
CITATION = {"id": "x", "file_path": "app.py", "start_line": 3, "end_line": 9, "code": "def f():\n    return 1",
            "language": "python"}
STEP = {"kind": "explanation", "text": "Returns one", "chunk_labels": ["C1"], "evidence": "return 1", "references": [REF]}
BUG = {"kind": "bug", "chunk_label": "C1", "severity": "high", "description": "Bad thing", "evidence": "return 1",
       "fix": "Do better", "confidence": 0.8, "references": [REF]}


def fake_backend(calls):
    def request(method, url, json=None, timeout=None):
        calls.append((method, url.split("8000")[-1], json))
        if url.endswith("/ingest"):
            return Reply({"repo_id": "octo-cat__my_repo__abc1234", "owner": "octo-cat", "repo": "my_repo",
                          "sha": "abc1234def", "file_count": 2, "chunk_count": 5,
                          "languages": {"Python": 40, "Markdown": 5}, "dependencies": {"python": ["requests"]},
                          "entry_points": ["app.py"],
                          "file_tree": {"name": "r", "type": "dir", "children": [{"name": "app.py", "type": "file"}]}})
        if url.endswith("/ask"):
            bug_scan = (json or {}).get("task_type") == "bug_scan"
            return Reply({"answer": "1. Returns one (app.py:3-9)", "task_type": (json or {}).get("task_type", "qa"),
                          "citations": [CITATION], "verified_findings": [BUG] if bug_scan else [STEP],
                          "unverified": [{"kind": "explanation", "text": "Made up", "reason": "evidence not found"}],
                          "retries": 0})
        if url.endswith("/report"):
            return Reply({"report": "# RepoPilot report\n\nbody"})
        if "/graph/" in url:
            return Reply({"nodes": ["app.py", "b.py"], "edges": [["app.py", "b.py"]], "external": ["requests"]})
        raise AssertionError(url)
    return request


@pytest.fixture
def app(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "request", fake_backend(calls))
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run()
    at.calls = calls
    return at


def analyze(at):
    at.sidebar.text_input[0].set_value("https://github.com/octo-cat/my_repo")
    at.sidebar.button[0].click().run()
    return at


def test_welcome_page_before_analysis(app):
    assert not app.exception
    assert len(app.tabs) == 0 and any("Paste a repository URL" in m.value for m in app.markdown)


def test_empty_url_gives_a_warning_not_a_request(app):
    app.sidebar.button[0].click().run()
    assert app.sidebar.warning and app.calls == []


def test_analyze_shows_tabs_and_architecture(app):
    analyze(app)
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Chat", "Architecture", "Bugs", "Review", "Report"]
    assert any(m.label == "Files indexed" and m.value == "2" for m in app.metric)
    assert ("GET", "/graph/octo-cat__my_repo__abc1234", None) in app.calls


def test_chat_question_shows_answer_citation_and_report(app):
    analyze(app)
    app.chat_input[0].set_value("What does f do?").run()
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert any("Returns one" in e.value for e in app.chat_message[1].markdown)
    assert any(e.label == "app.py:3-9" for e in app.expander)
    assert "# RepoPilot report" in app.tabs[4].markdown[0].value
    asks = [c for c in app.calls if c[1] == "/ask"]
    assert "task_type" not in asks[0][2]


def test_bugs_tab_forces_the_bug_scan_task(app):
    analyze(app)
    scan = [b for b in app.button if b.key == "scan_bug_scan"][0]
    app.text_input(key="focus_bug_scan").set_value("app.py")
    scan.click().run()
    assert not app.exception
    ask = [c for c in app.calls if c[1] == "/ask"][-1][2]
    assert ask["task_type"] == "bug_scan" and ask["question"] == "Find bugs in app.py"
    assert any("Bad thing" in m.value for m in app.tabs[2].markdown)


def test_backend_down_gives_a_friendly_message(monkeypatch):
    def down(*args, **kwargs):
        raise requests.ConnectionError()
    monkeypatch.setattr(requests, "request", down)
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run()
    at.sidebar.text_input[0].set_value("https://github.com/a/b")
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("Cannot reach the backend" in e.value for e in at.error)
