"""ChromaDB reads and writes. One collection per repository."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import chromadb

CHROMA_PATH = "chroma_db"
BATCH_SIZE = 100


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


def search(repo_id, query, top=20):
    from backend.ingestion.indexer import get_model  # avoids circular import
    col = client.get_collection(collection_name(repo_id))
    vector = next(iter(get_model().query_embed(query))).tolist()
    result = col.query(query_embeddings=[vector], n_results=min(top, col.count()))
    return result["ids"][0]
def search(repo_id: str, query_embedding: list[float], top: int = 8) -> list[dict]:
    collection = _client().get_collection(collection_name(repo_id))
    result = collection.query(query_embeddings=[query_embedding], n_results=top)
    return result["metadatas"][0]