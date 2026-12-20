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
    def __init__(self, payload=None, lines=(), ok=True):
        self._payload = payload
        self._lines = lines
        self.ok = ok

    def json(self):
        return self._payload

    def iter_lines(self):
        return iter(self._lines)


REF = {"file_path": "app.py", "start_line": 3, "end_line": 9}
CITATION = {"id": "x", "file_path": "app.py", "start_line": 3, "end_line": 9, "code": "def f():\n    return 1",
            "language": "python"}
STEP = {"kind": "explanation", "text": "Returns one", "chunk_labels": ["C1"], "evidence": "return 1", "references": [REF]}
BUG = {"kind": "bug", "chunk_label": "C1", "severity": "high", "description": "Bad thing", "evidence": "return 1",
       "fix": "Do better", "confidence": 0.8, "references": [REF]}


TRACE = [{"agent": "orchestrator", "seconds": 0.5, "output_chars": 20, "summary": "task type: qa"},
         {"agent": "verifier", "seconds": 1.5, "output_chars": 90, "summary": "1 verified, 1 unverified"}]


def stream_lines(result=None, error=None, cached=False):
    import json as j
    out = [] if cached else [j.dumps({"event": "agent", **t}).encode() for t in TRACE]
    if cached:
        out.append(j.dumps({"event": "cached"}).encode())
    if error:
        out.append(j.dumps({"event": "error", "status": 503, "detail": error}).encode())
    if result:
        out.append(j.dumps({"event": "result", "data": result}).encode())
    return out


def ask_result(task):
    return {"answer": "1. Returns one (app.py:3-9)", "task_type": task, "citations": [CITATION],
            "verified_findings": [BUG] if task == "bug_scan" else [STEP],
            "unverified": [{"kind": "explanation", "text": "Made up", "reason": "evidence not found"}],
            "retries": 0, "trace": TRACE}


def fake_backend(calls, stream=None):
    def request(method, url, json=None, timeout=None, stream_flag=None, **kwargs):
        calls.append((method, url.split("8000")[-1], json))
        if url.endswith("/ingest"):
            return Reply({"repo_id": "octo-cat__my_repo__abc1234", "owner": "octo-cat", "repo": "my_repo",
                          "sha": "abc1234def", "file_count": 2, "chunk_count": 5,
                          "languages": {"Python": 40, "Markdown": 5}, "dependencies": {"python": ["requests"]},
                          "entry_points": ["app.py"],
                          "file_tree": {"name": "r", "type": "dir", "children": [{"name": "app.py", "type": "file"}]}})
        if url.endswith("/ask/stream"):
            if stream is not None:
                return stream
            return Reply(lines=stream_lines(ask_result((json or {}).get("task_type") or "qa")))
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
    asks = [c for c in app.calls if c[1] == "/ask/stream"]
    assert "task_type" not in asks[0][2]


def test_how_i_got_this_panel_lists_each_agent(app):
    analyze(app)
    app.chat_input[0].set_value("What does f do?").run()
    assert not app.exception
    assert any(e.label == "How I got this" for e in app.expander)
    table = app.table[0].value
    assert list(table["Agent"]) == ["orchestrator", "verifier"]
    assert list(table["Seconds"]) == ["0.50", "1.50"]
    assert list(table["What it produced"]) == ["task type: qa", "1 verified, 1 unverified"]


def test_progress_shows_each_agent_as_it_finishes(app):
    analyze(app)
    app.chat_input[0].set_value("What does f do?").run()
    written = " ".join(m.value for m in app.status[0].markdown)
    assert "orchestrator" in written and "task type: qa" in written and "verifier" in written
    assert app.status[0].state == "complete"


def test_bugs_tab_forces_the_bug_scan_task(app):
    analyze(app)
    scan = [b for b in app.button if b.key == "scan_bug_scan"][0]
    app.text_input(key="focus_bug_scan").set_value("app.py")
    scan.click().run()
    assert not app.exception
    ask = [c for c in app.calls if c[1] == "/ask/stream"][-1][2]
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


def test_error_event_from_the_backend_is_shown_in_plain_words(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "request",
                        fake_backend(calls, Reply(lines=stream_lines(error="Gemini daily or per-minute limit reached."))))
    at = analyze(AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run())
    at.chat_input[0].set_value("q").run()
    assert not at.exception
    assert any("limit reached" in e.value for e in at.error)
    assert at.status[0].state == "error" and [m.name for m in at.chat_message] == []


def test_stream_that_ends_without_an_answer_is_reported(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "request", fake_backend(calls, Reply(lines=[])))
    at = analyze(AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run())
    at.chat_input[0].set_value("q").run()
    assert any("stopped before it sent an answer" in e.value for e in at.error)


def test_rejected_question_shows_the_server_message(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "request", fake_backend(
        calls, Reply({"detail": "Unknown repo_id. Analyze the repository first."}, ok=False)))
    at = analyze(AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run())
    at.chat_input[0].set_value("q").run()
    assert any("Unknown repo_id" in e.value for e in at.error)


def test_cached_answer_is_explained(monkeypatch):
    calls = []
    result = {**ask_result("qa"), "from_cache": True}
    monkeypatch.setattr(requests, "request", fake_backend(calls, Reply(lines=stream_lines(result, cached=True))))
    at = analyze(AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30).run())
    at.chat_input[0].set_value("q").run()
    assert not at.exception
    assert "cache" in " ".join(m.value for m in at.status[0].markdown)
    assert any("saved answer was used" in c.value for c in at.caption)
