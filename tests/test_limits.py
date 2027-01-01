from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import limits
from backend.api import routes
from backend.main import app

client = TestClient(app)
REPO = "o__r__abc1234"


class FakeGraph:
    def stream(self, initial, stream_mode=None):
        yield "values", {"verified_findings": [], "unverified": [], "chunks": []}


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "repos"
    data.mkdir(parents=True)
    (data / f"{REPO}.indexed").touch()
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    routes._cache.clear()


def ask(question, visitor="a", path="/ask"):
    return client.post(path, json={"repo_id": REPO, "question": question},
                       headers={"X-Visitor-ID": visitor})


def test_long_question_is_rejected(indexed):
    response = ask("x" * 501)
    assert response.status_code == 422 and "500" in response.json()["detail"]
    assert ask("x" * 500).status_code == 200


def test_each_visitor_gets_five_questions_an_hour(indexed):
    assert [ask(f"q{i}").status_code for i in range(5)] == [200] * 5
    blocked = ask("q5", path="/ask/stream")
    assert blocked.status_code == 429 and "Try again" in blocked.json()["detail"]
    assert int(blocked.headers["Retry-After"]) > 0
    assert ask("q5", visitor="b").status_code == 200


def test_a_saved_answer_does_not_use_the_limit(indexed):
    for i in range(5):
        ask(f"q{i}")
    assert ask("q0").status_code == 200


def test_daily_total_is_shared_by_all_visitors(indexed, monkeypatch):
    monkeypatch.setenv("QUESTIONS_PER_DAY", "2")
    assert ask("one", "a").status_code == 200
    assert ask("two", "b").status_code == 200
    blocked = ask("three", "c")
    assert blocked.status_code == 429 and "today" in blocked.json()["detail"]


def test_zero_switches_a_limit_off(indexed, monkeypatch):
    monkeypatch.setenv("QUESTIONS_PER_HOUR", "0")
    monkeypatch.setenv("QUESTIONS_PER_DAY", "0")
    assert all(ask(f"q{i}").status_code == 200 for i in range(30))


def test_unknown_repository_does_not_use_the_limit(indexed):
    for _ in range(8):
        response = client.post("/ask", json={"repo_id": "no__such__0000000", "question": "q"})
        assert response.status_code == 404
    assert ask("q").status_code == 200


def test_limit_frees_up_after_the_window(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(limits.time, "monotonic", lambda: now[0])
    for _ in range(5):
        limits.take_question("a")
    with pytest.raises(limits.LimitReached):
        limits.take_question("a")
    now[0] += limits.HOUR
    limits.take_question("a")


def test_only_three_analyses_an_hour_and_bad_urls_do_not_count(monkeypatch):
    def offline(owner, repo):
        raise routes.GitHubIngestionError("offline", status_code=502)
    monkeypatch.setattr(routes, "get_commit_sha", offline)
    for _ in range(5):
        assert client.post("/ingest", json={"repo_url": "nonsense"}).status_code == 400
    good = {"repo_url": "https://github.com/o/r"}
    assert [client.post("/ingest", json=good).status_code for _ in range(4)] == [502, 502, 502, 429]


def test_repository_with_too_many_files_is_refused(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    for i in range(3):
        (repo / f"f{i}.py").write_text("x = 1\n")
    monkeypatch.setattr(limits, "MAX_REPO_FILES", 2)
    monkeypatch.setattr(routes, "get_commit_sha", lambda o, r: "a" * 40)
    monkeypatch.setattr(routes, "download_repo", lambda o, r, s: Path(repo))
    response = client.post("/ingest", json={"repo_url": "https://github.com/o/r"})
    assert response.status_code == 413 and "limit is 2" in response.json()["detail"]
    assert not repo.exists()
