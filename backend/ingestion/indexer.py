"""Run the indexing pipeline: parse, embed, store, build the import graph."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding

from backend.ingestion.parser import chunk_file
from backend.retrieval import code_graph, vector_store

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Chunks embedded at a time. A small number needs much less memory (free servers have 512 MB).
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "4"))


@lru_cache(maxsize=1)
def get_model() -> TextEmbedding:
    # one thread and no memory arena: slower, but memory is returned after use
    return TextEmbedding(MODEL_NAME, threads=1, enable_cpu_mem_arena=False)


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    texts = [f"{c['file_path']}\n{c['symbol_name']}\n{c['code']}" for c in chunks]
    return [v.tolist() for v in get_model().passage_embed(texts, batch_size=EMBED_BATCH)]


def embed_query(query: str) -> list[float]:
    return next(iter(get_model().query_embed(query))).tolist()


def index_repository(repo_id: str, repo_path: Path | str, summary: dict) -> int:
    """Index a downloaded repository and return the number of chunks."""
    repo_path = Path(repo_path)
    data_dir = repo_path.parent
    chunks_file = data_dir / f"{repo_id}.chunks.json"
    marker = data_dir / f"{repo_id}.indexed"

    if marker.exists():
        return len(json.loads(chunks_file.read_text(encoding="utf-8")))

    chunks = []
    for rel_path in summary["files"]:
        chunks.extend(chunk_file(repo_path / rel_path, rel_path))

    collection = vector_store.reset_collection(repo_id)
    if chunks:
        vector_store.upsert_chunks(collection, chunks, embed_chunks(chunks))

    chunks_file.write_text(json.dumps(chunks), encoding="utf-8")
    graph = code_graph.build_graph(repo_path, summary["files"])
    code_graph.save_graph(graph, data_dir / f"{repo_id}.graph.json")
    (data_dir / f"{repo_id}.summary.json").write_text(json.dumps(summary), encoding="utf-8")
    marker.touch()  # written last, so a failed run is redone next time
    return len(chunks)
