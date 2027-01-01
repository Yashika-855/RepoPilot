"""API routes for repository ingestion and analysis."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import limits
from backend.ingestion.file_filter import analyze_repository_files
from backend.ingestion.github_client import (
    GitHubIngestionError,
    RepoTooLargeError,
    download_repo,
    get_commit_sha,
    make_repo_id,
    parse_repo_url,
)
from backend.ingestion.indexer import index_repository
from backend.agents.graph import build_graph
from backend.agents.state import TaskType
from backend.llm.gemini import LLMError
from backend.report import build_report
from backend.retrieval import code_graph

router = APIRouter()
logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    """Request payload for ingesting a public GitHub repository."""

    repo_url: str


def visitor_id(request: Request) -> str:
    """Who is asking. The web page sends an ID per browser session; otherwise the IP address is used.

    All visitors of a deployed web page reach the backend from one address, so the IP alone
    would make them share a limit. The ID can be faked, so there is also a daily total.
    """
    sent = request.headers.get("X-Visitor-ID", "")[:64]
    return sent or (request.client.host if request.client else "unknown")


def apply_limit(take, request: Request) -> None:
    try:
        take(visitor_id(request))
    except limits.LimitReached as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": str(exc.retry_after)}) from exc


def limit_ingest(payload: IngestRequest, request: Request) -> None:
    try:
        parse_repo_url(payload.repo_url)  # a mistyped URL must not use up the limit
    except GitHubIngestionError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    apply_limit(limits.take_ingest, request)


@router.post("/ingest", dependencies=[Depends(limit_ingest)])
def ingest_repository(payload: IngestRequest) -> dict:
    """Download a public GitHub repository and return its structural summary."""
    try:
        owner, repo = parse_repo_url(payload.repo_url)
        sha = get_commit_sha(owner, repo)
        repo_id = make_repo_id(owner, repo, sha)
        repo_path = download_repo(owner, repo, sha)
        summary = analyze_repository_files(repo_path)
        if summary["file_count"] > limits.MAX_REPO_FILES:
            shutil.rmtree(repo_path, ignore_errors=True)
            raise RepoTooLargeError(
                f"This repository has {summary['file_count']} readable files. "
                f"The limit is {limits.MAX_REPO_FILES}. Try a smaller repository."
            )
        chunk_count = index_repository(repo_id, repo_path, summary)
    except GitHubIngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Indexing failed")
        raise HTTPException(
            status_code=500, detail="Indexing failed. Check the server log."
        ) from exc

    return {
        "repo_id": repo_id,
        "owner": owner,
        "repo": repo,
        "sha": sha,
        "repo_url": payload.repo_url.strip(),
        "file_tree": summary["file_tree"],
        "files": summary["files"],
        "file_count": summary["file_count"],
        "languages": summary["languages"],
        "dependencies": summary["dependencies"],
        "entry_points": summary["entry_points"],
        "chunk_count": chunk_count,
    }


class AskRequest(BaseModel):
    repo_id: str
    question: str
    task_type: TaskType | None = None  # the UI can force a task, e.g. the Bugs tab


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


def ref_text(refs: list[dict]) -> str:
    return "; ".join(f"{r['file_path']}:{r['start_line']}-{r['end_line']}" for r in refs)


def format_answer(state: dict) -> dict:
    """Build the reply from verified findings only. Line numbers come from our own data."""
    verified = state.get("verified_findings", [])
    unverified = state.get("unverified", [])
    steps = [f for f in verified if f["kind"] == "explanation"]
    bugs = [f for f in verified if f["kind"] == "bug"]
    reviews = [f for f in verified if f["kind"] == "review"]

    parts = []
    if steps:
        parts.append("\n".join(f"{i}. {s['text']} ({ref_text(s['references'])})" for i, s in enumerate(steps, 1)))
    if bugs:
        parts.append("Bugs found:\n" + "\n".join(
            f"- [{b['severity']}] {b['description']} ({ref_text(b['references'])}) Fix: {b['fix']}" for b in bugs))
    if reviews:
        parts.append("Suggestions:\n" + "\n".join(
            f"- [{r['severity']}] {r['description']} ({ref_text(r['references'])}) Fix: {r['fix']}" for r in reviews))
    if not parts:
        task = state.get("task_type")
        parts.append({
            "bug_scan": "No verified bugs found in the retrieved code.",
            "review": "No verified bugs or suggestions found in the retrieved code.",
        }.get(task, "not found in the retrieved code"))
    if unverified:
        parts.append(f"{len(unverified)} item(s) could not be verified against the code and were left out.")

    by_label = {c["label"]: c for c in state.get("chunks", [])}
    citations, seen = [], set()
    for finding in verified:
        for label in finding.get("chunk_labels") or [finding.get("chunk_label")]:
            chunk = by_label.get(label)
            if chunk and chunk["id"] not in seen:
                seen.add(chunk["id"])
                citations.append({k: v for k, v in chunk.items() if k != "label"})
    return {
        "answer": "\n\n".join(parts),
        "task_type": state.get("task_type"),
        "citations": citations,
        "verified_findings": verified,
        "unverified": unverified,
        "retries": state.get("retry_count", 0),
        "trace": state.get("trace", []),
    }


_cache: OrderedDict = OrderedDict()  # (repo_id, question, task_type) -> result
CACHE_MAX = 64


def check_repo(repo_id: str) -> None:
    if not re.fullmatch(r"[\w.-]+", repo_id) or not Path(f"data/repos/{repo_id}.indexed").exists():
        raise HTTPException(404, "Unknown repo_id. Analyze the repository first.")


def cache_key(req: AskRequest) -> tuple:
    return (req.repo_id, " ".join(req.question.lower().split()), req.task_type)


def limit_question(req: AskRequest, request: Request) -> None:
    """Checked for web requests only. Scripts that call ask() directly are not limited."""
    if len(req.question) > limits.MAX_QUESTION_CHARS:
        raise HTTPException(422, f"The question is too long. The limit is {limits.MAX_QUESTION_CHARS} characters.")
    check_repo(req.repo_id)
    if cache_key(req) not in _cache:  # a saved answer costs no model requests
        apply_limit(limits.take_question, request)


def answer_events(req: AskRequest):
    """Run the agents and yield progress events, then one result (or error) event.

    A repeated question about the same indexed commit is answered from the cache.
    """
    key = cache_key(req)
    if key in _cache:
        _cache.move_to_end(key)
        yield {"event": "cached"}
        yield {"event": "result", "data": {**_cache[key], "from_cache": True}}
        return
    initial = {"query": req.question, "repo_id": req.repo_id}
    if req.task_type:
        initial["task_type"] = req.task_type
    final = None
    try:
        for mode, chunk in get_graph().stream(initial, stream_mode=["updates", "values"]):
            if mode == "updates":
                for output in chunk.values():
                    for entry in (output or {}).get("trace", []):
                        yield {"event": "agent", **entry}
            else:
                final = chunk
    except LLMError as exc:
        yield {"event": "error", "status": 503, "detail": str(exc)}
        return
    except Exception:
        logger.exception("Answering failed")
        yield {"event": "error", "status": 500, "detail": "Something went wrong while answering. Please try again."}
        return
    result = format_answer(final or {})
    _cache[key] = result
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    yield {"event": "result", "data": result}


@router.post("/ask", dependencies=[Depends(limit_question)])
def ask(req: AskRequest) -> dict:
    """Run the agents on a question about an indexed repository."""
    check_repo(req.repo_id)
    for event in answer_events(req):
        if event["event"] == "error":
            raise HTTPException(event["status"], event["detail"])
        if event["event"] == "result":
            return event["data"]
    raise HTTPException(500, "Something went wrong while answering. Please try again.")


@router.post("/ask/stream", dependencies=[Depends(limit_question)])
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Same as /ask, but sends one JSON line per finished agent so the UI can show progress."""
    check_repo(req.repo_id)
    lines = (json.dumps(event) + "\n" for event in answer_events(req))
    return StreamingResponse(lines, media_type="application/x-ndjson")


REPORT_REPO_ID = re.compile(r"[A-Za-z0-9-]+__[A-Za-z0-9._-]+__[0-9a-f]{7}")


class ReportRequest(BaseModel):
    """The result returned by /ask, sent back so the report matches what the user saw."""

    repo_id: str
    question: str
    task_type: str | None = None
    verified_findings: list[dict] = []
    unverified: list[dict] = []


@router.post("/report")
def report(req: ReportRequest) -> dict:
    """Build a Markdown report from an /ask result. No model calls."""
    if not REPORT_REPO_ID.fullmatch(req.repo_id):
        raise HTTPException(422, "Invalid repo_id.")
    try:
        text = build_report(req.model_dump())
    except (KeyError, TypeError, ValueError) as exc:
        logger.exception("Report failed")
        raise HTTPException(422, "The result could not be turned into a report.") from exc
    return {"report": text}


@router.get("/graph/{repo_id}")
def import_graph(repo_id: str) -> dict:
    """Return the import graph of an indexed repository: edges mean "file A imports file B"."""
    path = Path("data/repos") / f"{repo_id}.graph.json"
    if not re.fullmatch(r"[\w.-]+", repo_id) or not path.exists():
        raise HTTPException(404, "Unknown repo_id. Analyze the repository first.")
    graph = code_graph.load_graph(path)
    return {
        "nodes": sorted(graph.nodes),
        "edges": sorted([a, b] for a, b in graph.edges),
        "external": list(graph.graph.get("external", [])),
    }
