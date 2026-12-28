"""ChromaDB reads and writes. One collection per repository."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import chromadb

CHROMA_PATH = "chroma_db"
BATCH_SIZE = 100
CANDIDATES = 200  # fetched before source files are moved to the front
SECONDARY_DIRS = {"test", "tests", "docs", "examples"}
SECONDARY_WORDS = re.compile(r"\b(tests?|testing files?|docs?|documentation|examples?|readme|changelog)\b", re.I)


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def collection_name(repo_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]", repo_id) and ".." not in repo_id:
        return repo_id
    return "repo-" + hashlib.sha1(repo_id.encode()).hexdigest()


def reset_collection(repo_id: str):
    """Delete any half-built collection and create a fresh one."""
    name = collection_name(repo_id)
    try:
        _client().delete_collection(name)
    except Exception:  # it did not exist yet
        pass
    return _client().create_collection(name, metadata={"hnsw:space": "cosine"})


def upsert_chunks(collection, chunks: list[dict], embeddings: list[list[float]]) -> None:
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings[i:i + BATCH_SIZE],
            documents=[c["code"] for c in batch],
            metadatas=batch,
        )


def is_secondary(path: str) -> bool:
    """True for tests, docs and examples, which tend to crowd out source code."""
    return path.lower().endswith(".md") or bool(SECONDARY_DIRS & set(path.lower().split("/")[:-1]))


def prefer_source(items: list, query: str, path_of) -> list:
    """Move source files first, keeping rank order, unless the query asks for the others."""
    if SECONDARY_WORDS.search(query):
        return items
    return sorted(items, key=lambda item: is_secondary(path_of(item)))


def search(repo_id: str, query_embedding: list[float], top: int = 8, query: str = "") -> list[dict]:
    collection = _client().get_collection(collection_name(repo_id))
    result = collection.query(query_embeddings=[query_embedding], n_results=max(top, CANDIDATES))
    return prefer_source(result["metadatas"][0], query, lambda m: m["file_path"])[:top]
