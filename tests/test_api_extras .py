import pytest
from fastapi.testclient import TestClient

from backend.agents import orchestrator
from backend.api import routes
from backend.main import app
from backend.retrieval.code_graph import build_graph, save_graph

client = TestClient(app)


def test_orchestrator_keeps_a_task_chosen_by_the_ui(monkeypatch):
    def boom(prompt, schema):
        raise AssertionError("Gemini must not be called")
    monkeypatch.setattr(orchestrator, "ask_structured", boom)
    assert orchestrator.run({"query": "q", "task_type": "bug_scan"}) == {"task_type": "bug_scan"}


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "repos"
    data.mkdir(parents=True)
    (data / "o__r__abc1234.indexed").touch()
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("import b\nimport requests\n")
    (src / "b.py").write_text("x = 1\n")
    save_graph(build_graph(src, ["a.py", "b.py"]), data / "o__r__abc1234.graph.json")
    return "o__r__abc1234"


def test_ask_passes_a_forced_task_type_to_the_graph(indexed, monkeypatch):
    seen = {}

    class FakeGraph:
        def stream(self, initial, stream_mode=None):
            seen.update(initial)
            yield "values", {"task_type": initial.get("task_type"), "verified_findings": [], "unverified": [],
                             "chunks": []}

    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    routes._cache.clear()
    ok = client.post("/ask", json={"repo_id": indexed, "question": "find bugs", "task_type": "bug_scan"})
    assert ok.status_code == 200 and seen["task_type"] == "bug_scan"
    seen.clear()
    client.post("/ask", json={"repo_id": indexed, "question": "plain question"})
    assert "task_type" not in seen
    bad = client.post("/ask", json={"repo_id": indexed, "question": "q", "task_type": "delete_everything"})
    assert bad.status_code == 422


def test_graph_endpoint_returns_edges_and_external_packages(indexed):
    body = client.get(f"/graph/{indexed}").json()
    assert body["edges"] == [["a.py", "b.py"]]
    assert body["nodes"] == ["a.py", "b.py"]
    assert body["external"] == ["requests"]


def test_graph_endpoint_rejects_unknown_and_unsafe_ids(indexed):
    assert client.get("/graph/nope__x__abc1234").status_code == 404
    assert client.get("/graph/..%2Fsecret").status_code == 404
