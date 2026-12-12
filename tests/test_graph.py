import json

import pytest

from backend.agents import (bug_detector, explainer, orchestrator, repository, retrieval,
                            reviewer, verifier)
from backend.agents.graph import build_graph
from backend.agents.state import Findings, Finding, Plan

REAL_VERIFIER = verifier.run  # saved before any test replaces it
CODE = "def f(x):\n    q = 'SELECT ' + x\n    return q\n"
CHUNK = {"id": "a.py::f:1", "file_path": "a.py", "start_line": 1, "end_line": 3, "symbol_name": "f",
         "symbol_type": "function", "language": "python", "code": CODE.rstrip("\n"), "imports": ""}


def stub_agents(monkeypatch, task_type, calls):
    """Replace every agent with a stand-in that records that it ran."""
    def make(name, result):
        def run(state):
            calls.append(name)
            return result(state) if callable(result) else result
        return run

    monkeypatch.setattr(orchestrator, "run", make("orchestrator", {"task_type": task_type}))
    monkeypatch.setattr(repository, "run", make("repository", {"focus_files": []}))
    monkeypatch.setattr(retrieval, "run", make("retrieval", {"chunks": []}))
    monkeypatch.setattr(explainer, "run", make("explainer", {"explanation": []}))
    monkeypatch.setattr(bug_detector, "run", make("bug_detector", {"bugs": []}))
    monkeypatch.setattr(reviewer, "run", make("reviewer", {"review": []}))
    monkeypatch.setattr(verifier, "run", make("verifier", {"retry_needed": False}))


@pytest.mark.parametrize("task_type, analysts", [
    ("qa", ["explainer"]),
    ("architecture", ["explainer"]),
    ("dependency", ["explainer"]),
    ("bug_scan", ["bug_detector"]),
    ("review", ["bug_detector", "reviewer"]),
])
def test_routing(monkeypatch, task_type, analysts):
    calls = []
    stub_agents(monkeypatch, task_type, calls)
    build_graph().invoke({"query": "q", "repo_id": "r"})
    assert calls[:3] == ["orchestrator", "repository", "retrieval"]
    assert sorted(calls[3:-1]) == sorted(analysts)
    assert calls[-1] == "verifier"


def test_retry_loop_stops_after_two_retries(monkeypatch, tmp_path):
    """An analyst that always makes a false claim must not loop forever."""
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "a.py").write_text(CODE)
    monkeypatch.setattr(verifier, "REPOS_DIR", tmp_path)
    seen_retry_counts = []
    stub_agents(monkeypatch, "qa", [])

    def fake_retrieval(state):
        seen_retry_counts.append(state.get("retry_count", 0))
        return {"chunks": [{**CHUNK, "label": "C1"}]}

    monkeypatch.setattr(retrieval, "run", fake_retrieval)
    monkeypatch.setattr(explainer, "run", lambda s: {"explanation": [{
        "text": "uses eval", "chunk_labels": ["C1"], "evidence": "eval(x)",
        "references": [{"file_path": "a.py", "start_line": 1, "end_line": 3}]}]})
    # the real verifier rejects the false claim on disk, so Gemini is never needed
    monkeypatch.setattr(verifier, "run", REAL_VERIFIER)

    state = build_graph().invoke({"query": "q", "repo_id": "r"})
    assert seen_retry_counts == [0, 1, 2]          # first try plus exactly 2 retries
    assert state["retry_count"] == 2
    assert state["retry_needed"] is False
    assert state["verified_findings"] == []
    assert len(state["unverified"]) == 1


def test_full_pipeline_with_mocked_gemini(monkeypatch, tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "a.py").write_text(CODE)
    monkeypatch.setattr(verifier, "REPOS_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "repos").mkdir(parents=True)
    (tmp_path / "data" / "repos" / "r.chunks.json").write_text(json.dumps([CHUNK]))
    monkeypatch.setattr(retrieval, "hybrid_search", lambda repo, q, top=8: [CHUNK])

    def fake_gemini(prompt, schema):
        if schema is Plan:
            return Plan(task_type="bug_scan")
        if schema is retrieval.SearchQueries:
            return schema(queries=["sql string"])
        if schema is Findings:
            return Findings(items=[
                Finding(chunk_label="C1", severity="high", description="SQL from string",
                        evidence="q = 'SELECT ' + x", fix="use parameters", confidence=0.9),
                Finding(chunk_label="C7", severity="low", description="invented label",
                        evidence="whatever", fix="-", confidence=0.5),
            ])
        if schema is verifier.Verdicts:
            return schema(items=[{"index": 0, "supported": True}])
        raise AssertionError(f"unexpected schema {schema}")

    for module in (orchestrator, retrieval, bug_detector, verifier):
        monkeypatch.setattr(module, "ask_structured", fake_gemini)
    state = build_graph().invoke({"query": "find bugs", "repo_id": "r"})
    assert state["task_type"] == "bug_scan"
    assert [f["description"] for f in state["verified_findings"]] == ["SQL from string"]
    assert state["verified_findings"][0]["references"] == [
        {"file_path": "a.py", "start_line": 1, "end_line": 3}]
    assert state["retry_needed"] is False
