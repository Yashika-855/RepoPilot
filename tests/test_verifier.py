import pytest

from backend.agents import verifier as v
from backend.llm.gemini import LLMError

CODE = "def f(x):\n    q = 'SELECT ' + x\n    return q\n"


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "a.py").write_text(CODE)
    monkeypatch.setattr(v, "REPOS_DIR", tmp_path)


def no_model(monkeypatch):
    """Fail the test if the verifier calls Gemini."""
    def boom(prompt, schema):
        raise AssertionError("Gemini must not be called")
    monkeypatch.setattr(v, "ask_structured", boom)


def model_says(monkeypatch, supported):
    monkeypatch.setattr(
        v, "ask_structured",
        lambda prompt, schema: schema(items=[{"index": i, "supported": supported} for i in range(20)]),
    )


def step(evidence="q = 'SELECT ' + x", labels=("C1",), start=1, end=3, path="a.py", text="builds a query"):
    return {"text": text, "chunk_labels": list(labels), "evidence": evidence,
            "references": [{"file_path": path, "start_line": start, "end_line": end}]}


def run(explanation, **extra):
    return v.run({"repo_id": "r", "chunks": [{"label": "C1"}], "explanation": explanation, **extra})


def test_real_claim_is_verified_ignoring_whitespace(monkeypatch):
    model_says(monkeypatch, True)
    out = run([step(evidence="q   =\n 'SELECT '+x")])
    assert len(out["verified_findings"]) == 1
    assert out["unverified"] == []
    assert out["retry_needed"] is False


def test_false_claim_is_rejected(monkeypatch):
    no_model(monkeypatch)
    out = run([step(evidence="eval(user_input)", text="uses eval")])
    assert out["verified_findings"] == []
    assert out["unverified"][0]["reason"] == "evidence not found in the cited lines"


@pytest.mark.parametrize("bad", [
    step(labels=("C9",)),                       # label was never retrieved
    step(start=50, end=60),                     # lines do not exist
    step(path="missing.py"),                    # file does not exist
    step(path="../../etc/passwd"),              # path escapes the repository
    step(evidence="   "),                       # empty evidence
    step(evidence="x"),                         # evidence too short to mean anything
])
def test_bad_items_are_rejected_without_calling_gemini(monkeypatch, bad):
    no_model(monkeypatch)
    out = run([bad])
    assert out["verified_findings"] == []
    assert len(out["unverified"]) == 1


def test_claim_rejected_by_the_model(monkeypatch):
    model_says(monkeypatch, False)
    out = run([step(text="closes the file")])
    assert out["verified_findings"] == []
    assert out["unverified"][0]["reason"] == "claim does not follow from the cited lines"


def test_bugs_and_reviews_are_checked_too(monkeypatch):
    model_says(monkeypatch, True)
    finding = {"chunk_label": "C1", "severity": "high", "description": "SQL from string",
               "evidence": "q = 'SELECT ' + x", "fix": "f", "confidence": 0.9,
               "references": [{"file_path": "a.py", "start_line": 1, "end_line": 3}]}
    fake = {**finding, "evidence": "does_not_exist()"}
    out = v.run({"repo_id": "r", "chunks": [{"label": "C1"}], "bugs": [finding, fake], "review": [finding]})
    assert [f["kind"] for f in out["verified_findings"]] == ["bug", "review"]
    assert len(out["unverified"]) == 1


@pytest.mark.parametrize("retry_count, expected_retry, expected_count", [
    (0, True, 1),
    (1, True, 2),
    (2, False, 2),   # the limit: never more than 2 retries
])
def test_retry_limit(monkeypatch, retry_count, expected_retry, expected_count):
    no_model(monkeypatch)
    out = run([step(evidence="not in the file")], retry_count=retry_count)
    assert out["retry_needed"] is expected_retry
    assert out["retry_count"] == expected_count


def test_no_retry_when_at_most_a_third_fail(monkeypatch):
    model_says(monkeypatch, True)
    good = [step(), step(), step()]
    out = run(good + [step(evidence="not in the file")])  # 1 of 4 failed
    assert out["retry_needed"] is False
    out = run(good[:2] + [step(evidence="nope")])         # 1 of 3 failed: exactly a third
    assert out["retry_needed"] is False


def test_model_outage_leaves_items_unverified_without_retry(monkeypatch):
    def down(prompt, schema):
        raise LLMError("down")
    monkeypatch.setattr(v, "ask_structured", down)
    out = run([step()])
    assert out["verified_findings"] == []
    assert "unavailable" in out["unverified"][0]["reason"]
    assert out["retry_needed"] is False


def test_nothing_to_check(monkeypatch):
    no_model(monkeypatch)
    out = v.run({"repo_id": "r", "chunks": []})
    assert out == {"verified_findings": [], "unverified": [], "retry_needed": False, "retry_count": 0}
