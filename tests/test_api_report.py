from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)
REF = {"file_path": "app.py", "start_line": 3, "end_line": 9}
BODY = {
    "repo_id": "octo-cat__my_repo__abc1234",
    "question": "How is risk decided?",
    "task_type": "qa",
    "verified_findings": [{"kind": "explanation", "text": "Uses a 0.5 cut-off", "chunk_labels": ["C1"],
                           "evidence": "risk_prob >= 0.5", "references": [REF]}],
    "unverified": [],
}


def test_report_endpoint_returns_markdown_with_github_links():
    response = client.post("/report", json=BODY)
    assert response.status_code == 200
    text = response.json()["report"]
    assert text.startswith("# RepoPilot report")
    assert "Uses a 0.5 cut-off" in text
    assert "https://github.com/octo-cat/my_repo/blob/abc1234/app.py#L3-L9" in text


def test_report_rejects_a_bad_repo_id():
    for bad in ["nope", "a/b__c__abc1234", "owner__repo__zzzzzzz", "../x__y__abc1234"]:
        assert client.post("/report", json={**BODY, "repo_id": bad}).status_code == 422


def test_report_rejects_malformed_findings():
    broken = {**BODY, "verified_findings": [{"kind": "explanation"}]}
    assert client.post("/report", json=broken).status_code == 422
    assert client.post("/report", json={"question": "q"}).status_code == 422
