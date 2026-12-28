"""RepoPilot evaluation. Run from the project root:

    python -m eval.run_eval retrieval          # no Gemini calls
    python -m eval.run_eval agents             # full pipeline, uses Gemini quota
    python -m eval.run_eval baseline           # plain Gemini, no retrieval
    python -m eval.run_eval report             # builds eval/results/results.md

Each run saves as it goes, so rerun after a rate limit to continue.
Delete a file in eval/results/ to redo that step (always do this after a fix).
"""

import csv
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from backend.api.routes import AskRequest, ask
from backend.ingestion.file_filter import analyze_repository_files
from backend.ingestion.github_client import download_repo, make_repo_id, parse_repo_url
from backend.ingestion.indexer import embed_query, index_repository
from backend.llm.gemini import ask_text
from backend.retrieval import vector_store
from backend.retrieval.bm25 import hybrid_search

QUESTIONS = Path("eval/questions.json")
OUT = Path("eval/results")
TOP = 5
UNAVAILABLE = "claim check unavailable"


def load(name):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def index(q):
    """Index the repository at the commit recorded in the question, not at HEAD."""
    owner, repo = parse_repo_url(q["repo_url"])
    repo_id = make_repo_id(owner, repo, q["sha"])
    path = download_repo(owner, repo, q["sha"])
    index_repository(repo_id, path, analyze_repository_files(path))
    return repo_id


def hit(chunks, expected_files):
    return any(c["file_path"] in expected_files for c in chunks[:TOP])


def retrieval(questions):
    rows = {}
    for q in questions:
        repo_id = index(q)
        vector = vector_store.search(repo_id, embed_query(q["question"]), top=TOP)
        hybrid = hybrid_search(repo_id, q["question"], top=TOP)
        rows[q["question"]] = {"vector": hit(vector, q["expected_files"]),
                               "hybrid": hit(hybrid, q["expected_files"])}
        print(rows[q["question"]], q["question"])
    save("retrieval.json", rows)


def agents(questions):
    rows = load("agents.json")
    for q in questions:
        if q["question"] in rows:
            continue
        result = ask(AskRequest(repo_id=index(q), question=q["question"]))
        if any(f.get("reason", "").startswith(UNAVAILABLE) for f in result["unverified"]):
            print("Gemini unavailable, stopping. Rerun later.")
            break
        rows[q["question"]] = result
        save("agents.json", rows)
        print("done:", q["question"])
        time.sleep(5)

    sheet = OUT / "citations_to_check.csv"
    if sheet.exists():
        print(f"{sheet} exists, not overwriting your marks.")
        return
    with sheet.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "claim", "reference", "supports (y/n)"])
        for question, result in rows.items():
            for finding in result["verified_findings"]:
                claim = finding.get("text") or finding.get("description")
                for r in finding.get("references", []):
                    ref = f"{r['file_path']}:{r['start_line']}-{r['end_line']}"
                    writer.writerow([question, claim, ref, ""])


def baseline(questions):
    rows = load("baseline.json")
    for q in questions:
        if q["question"] in rows:
            continue
        answer = ask_text(
            f"Repository: {q['repo_url']}\nQuestion: {q['question']}\n"
            "Answer briefly and name the file paths involved."
        )
        rows[q["question"]] = {"answer": answer,
                               "hit": any(p in answer for p in q["expected_files"])}
        save("baseline.json", rows)
        print(rows[q["question"]]["hit"], q["question"])
        time.sleep(5)


def pct(good, total):
    return f"{100 * good / total:.0f}% ({good}/{total})" if total else "not measured"


def report(questions):
    r, a, b = load("retrieval.json"), load("agents.json"), load("baseline.json")
    verified = sum(len(x["verified_findings"]) for x in a.values())
    total = verified + sum(len(x["unverified"]) for x in a.values())
    cited = {q["question"]: q["expected_files"] for q in questions}
    named = sum(any(c["file_path"] in cited.get(k, []) for c in x["citations"]) for k, x in a.items())

    marks = []
    sheet = OUT / "citations_to_check.csv"
    if sheet.exists():
        with sheet.open(encoding="utf-8-sig") as f:
            marks = [row["supports (y/n)"].strip().lower() for row in csv.DictReader(f)]
        marks = [m for m in marks if m in ("y", "n")]

    table = [
        ("Retrieval hit rate@5, vector only", pct(sum(x["vector"] for x in r.values()), len(r))),
        ("Retrieval hit rate@5, hybrid", pct(sum(x["hybrid"] for x in r.values()), len(r))),
        ("Correct file named, plain Gemini", pct(sum(x["hit"] for x in b.values()), len(b))),
        ("Correct file cited, RepoPilot", pct(named, len(a))),
        ("Verification pass rate", pct(verified, total)),
        ("Citation accuracy (hand checked)", pct(marks.count("y"), len(marks))),
    ]
    text = "| Metric | Result |\n| --- | --- |\n" + "".join(f"| {k} | {v} |\n" for k, v in table)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    steps = {"retrieval": retrieval, "agents": agents, "baseline": baseline, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]](json.loads(QUESTIONS.read_text(encoding="utf-8")))
