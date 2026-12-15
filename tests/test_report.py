from backend.report import build_report, parse_repo_id, ref_link

REPO = "octo-cat__my_repo__abc1234"
REF = {"file_path": "src/a b.py", "start_line": 3, "end_line": 9}


def step(text="Checks the token"):
    return {"kind": "explanation", "text": text, "chunk_labels": ["C1"], "evidence": "x", "references": [REF]}


def finding(kind, severity="high"):
    return {"kind": kind, "chunk_label": "C1", "severity": severity, "description": "SQL from\nstring",
            "evidence": "q = `a` + x", "fix": "use parameters", "confidence": 0.9, "references": [REF]}


def result(task, verified=(), unverified=()):
    return {"repo_id": REPO, "question": "what\n  happens?", "task_type": task,
            "verified_findings": list(verified), "unverified": list(unverified)}


def test_parse_repo_id():
    assert parse_repo_id(REPO) == ("octo-cat", "my_repo", "abc1234")
    assert parse_repo_id("a__b__c__d__1234567") == ("a", "b__c__d", "1234567")


def test_github_link_has_sha_path_and_lines():
    assert ref_link(REPO, REF) == "https://github.com/octo-cat/my_repo/blob/abc1234/src/a%20b.py#L3-L9"


def test_question_report_has_only_relevant_sections():
    report = build_report(result("qa", [step()]))
    assert "## Explanation" in report and "## Key files" in report and "## Summary" in report
    assert "## Bugs" not in report and "## Improvements" not in report and "## Unverified" not in report
    assert "[`src/a b.py:3-9`](https://github.com/octo-cat/my_repo/blob/abc1234/src/a%20b.py#L3-L9)" in report
    assert "**Question:** what happens?" in report


def test_bug_scan_report_shows_evidence_and_fix_on_clean_lines():
    report = build_report(result("bug_scan", [finding("bug")]))
    assert "## Bugs" in report and "## Explanation" not in report and "## Improvements" not in report
    assert "SQL from string" in report
    assert "Evidence: `q = 'a' + x`" in report      # backticks cannot break the formatting
    assert "Confidence: 90%" in report


def test_review_report_has_bugs_and_improvements():
    report = build_report(result("review", [finding("bug"), finding("review", "low")]))
    assert "## Bugs" in report and "## Improvements" in report


def test_empty_results_say_so():
    assert "Not found in the retrieved code." in build_report(result("qa"))
    assert "No verified bugs found" in build_report(result("bug_scan"))
    assert "## Key files" not in build_report(result("bug_scan"))


def test_unverified_items_are_listed_separately():
    bad = {**step("Invented claim"), "reason": "evidence not found in the cited lines"}
    report = build_report(result("qa", [step()], [bad]))
    assert "## Unverified items" in report
    assert "Invented claim - *evidence not found in the cited lines*" in report
    assert report.index("## Unverified items") > report.index("## Explanation")
