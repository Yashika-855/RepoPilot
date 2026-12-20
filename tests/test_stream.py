import json

import pytest
from fastapi.testclient import TestClient

from backend.agents import (bug_detector, explainer, orchestrator, repository, retrieval, reviewer, verifier)
from backend.agents.graph import build_graph
from backend.api import routes
from backend.llm.gemini import LLMError
from backend.main import app

client = TestClient(app)
REPO = "o__r__abc1234"


@pytest.fixture(autouse=True)
def indexed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "repos").mkdir(parents=True)
    (tmp_path / "data" / "repos" / f"{REPO}.indexed").touch()
    routes._cache.clear()


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


class FakeGraph:
    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    def stream(self, initial, stream_mode=None):
        self.calls += 1
        yield "values", {"query": initial["query"]}
        yield "updates", {"orchestrator": {"task_type": "qa", "trace": [
            {"agent": "orchestrator", "seconds": 0.5, "output_chars": 20, "summary": "task type: qa"}]}}
        if self.error:
            raise self.error
        yield "updates", {"verifier": {"trace": [
            {"agent": "verifier", "seconds": 1.5, "output_chars": 90, "summary": "1 verified, 0 unverified"}]}}
        yield "values", {"task_type": "qa", "verified_findings": [], "unverified": [], "chunks": [],
                         "trace": [{"agent": "orchestrator"}, {"agent": "verifier"}]}


def test_stream_sends_one_line_per_agent_then_the_result(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    response = client.post("/ask/stream", json={"repo_id": REPO, "question": "q"})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    got = events(response)
    assert [e["event"] for e in got] == ["agent", "agent", "result"]
    assert got[0]["agent"] == "orchestrator" and got[1]["summary"] == "1 verified, 0 unverified"
    assert got[2]["data"]["task_type"] == "qa"
    assert [t["agent"] for t in got[2]["data"]["trace"]] == ["orchestrator", "verifier"]


def test_a_repeated_question_is_answered_from_the_cache(monkeypatch):
    graph = FakeGraph()
    monkeypatch.setattr(routes, "get_graph", lambda: graph)
    body = {"repo_id": REPO, "question": "How is  risk decided?"}
    client.post("/ask/stream", json=body)
    again = events(client.post("/ask/stream", json={**body, "question": "how is risk decided?"}))
    assert [e["event"] for e in again] == ["cached", "result"]
    assert again[1]["data"]["from_cache"] is True
    assert graph.calls == 1
    assert client.post("/ask", json=body).json()["from_cache"] is True       # /ask shares the cache
    client.post("/ask/stream", json={**body, "task_type": "bug_scan"})        # a different task is a different key
    assert graph.calls == 2


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    monkeypatch.setattr(routes, "CACHE_MAX", 3)
    for i in range(5):
        client.post("/ask", json={"repo_id": REPO, "question": f"q{i}"})
    assert len(routes._cache) == 3


def test_model_errors_become_a_readable_event_and_are_not_cached(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph(LLMError("Gemini limit reached.")))
    got = events(client.post("/ask/stream", json={"repo_id": REPO, "question": "q"}))
    assert got[-1] == {"event": "error", "status": 503, "detail": "Gemini limit reached."}
    assert routes._cache == {}
    assert client.post("/ask", json={"repo_id": REPO, "question": "q"}).status_code == 503


def test_unexpected_errors_hide_the_details(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph(RuntimeError("secret path /etc/x")))
    got = events(client.post("/ask/stream", json={"repo_id": REPO, "question": "q"}))
    assert got[-1]["status"] == 500 and "secret" not in json.dumps(got[-1])
    assert client.post("/ask", json={"repo_id": REPO, "question": "q"}).status_code == 500


def test_unknown_repository_is_rejected_before_streaming():
    assert client.post("/ask/stream", json={"repo_id": "nope__x__abc1234", "question": "q"}).status_code == 404


def test_real_graph_records_a_trace_entry_for_every_agent_run(monkeypatch):
    def stub(result):
        return lambda state: dict(result)
    monkeypatch.setattr(orchestrator, "run", stub({"task_type": "review"}))
    monkeypatch.setattr(repository, "run", stub({"focus_files": ["a.py"]}))
    monkeypatch.setattr(retrieval, "run", stub({"chunks": [1, 2]}))
    monkeypatch.setattr(explainer, "run", stub({"explanation": []}))
    monkeypatch.setattr(bug_detector, "run", stub({"bugs": [1]}))
    monkeypatch.setattr(reviewer, "run", stub({"review": [1, 2, 3]}))
    monkeypatch.setattr(verifier, "run", stub({"verified_findings": [1], "unverified": [], "retry_needed": False}))
    state = build_graph().invoke({"query": "q", "repo_id": "r"})
    trace = state["trace"]
    assert [t["agent"] for t in trace][:3] == ["orchestrator", "repository", "retrieval"]
    assert {t["agent"] for t in trace} == {"orchestrator", "repository", "retrieval", "bug_detector", "reviewer",
                                           "verifier"}
    by_agent = {t["agent"]: t for t in trace}
    assert by_agent["retrieval"]["summary"] == "2 code chunk(s) retrieved"
    assert by_agent["reviewer"]["summary"] == "3 suggestion(s)"
    assert by_agent["verifier"]["summary"] == "1 verified, 0 unverified"
    assert all(t["seconds"] >= 0 and t["output_chars"] > 0 for t in trace)


def test_streaming_a_real_graph_end_to_end(monkeypatch):
    monkeypatch.setattr(orchestrator, "run", lambda s: {"task_type": "qa"})
    monkeypatch.setattr(repository, "run", lambda s: {"focus_files": []})
    monkeypatch.setattr(retrieval, "run", lambda s: {"chunks": []})
    monkeypatch.setattr(explainer, "run", lambda s: {"explanation": []})
    monkeypatch.setattr(verifier, "run", lambda s: {"verified_findings": [], "unverified": [], "retry_needed": False})
    monkeypatch.setattr(routes, "get_graph", build_graph)
    got = events(client.post("/ask/stream", json={"repo_id": REPO, "question": "q"}))
    assert [e["agent"] for e in got if e["event"] == "agent"] == [
        "orchestrator", "repository", "retrieval", "explainer", "verifier"]
    assert got[-1]["event"] == "result" and got[-1]["data"]["answer"] == "not found in the retrieved code"
    assert len(got[-1]["data"]["trace"]) == 5
