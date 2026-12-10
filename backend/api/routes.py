"""API routes for repository ingestion and analysis."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.ingestion.file_filter import analyze_repository_files
from backend.ingestion.github_client import (
    GitHubIngestionError,
    download_repo,
    get_commit_sha,
    make_repo_id,
    parse_repo_url,
)
from backend.ingestion.indexer import index_repository

router = APIRouter()
logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    """Request payload for ingesting a public GitHub repository."""

    repo_url: str


@router.post("/ingest")
def ingest_repository(payload: IngestRequest) -> dict:
    """Download a public GitHub repository and return its structural summary."""
    try:
        owner, repo = parse_repo_url(payload.repo_url)
        sha = get_commit_sha(owner, repo)
        repo_id = make_repo_id(owner, repo, sha)
        repo_path = download_repo(owner, repo, sha)
        summary = analyze_repository_files(repo_path)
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
