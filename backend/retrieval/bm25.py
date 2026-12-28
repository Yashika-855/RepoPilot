"""Keyword search and hybrid search."""

import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.ingestion.indexer import embed_query
from backend.retrieval import vector_store


def tokenize(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf(ranked_lists, k=60, top=8):
    scores = {}
    for ids in ranked_lists:
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top]


@lru_cache(maxsize=8)
def load_index(repo_id):
    path = Path("data/repos") / f"{repo_id}.chunks.json"
    chunks = json.loads(path.read_text(encoding="utf-8"))
    corpus = [tokenize(f"{c['symbol_name']} {c['file_path']} {c['code']}") for c in chunks]
    return {c["id"]: c for c in chunks}, BM25Okapi(corpus)


def hybrid_search(repo_id, query, top=8):
    by_id, bm25 = load_index(repo_id)
    ids = list(by_id)
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    matched = [ids[i] for i in order if scores[i] != 0]
    keyword_ids = vector_store.prefer_source(matched, query, lambda i: by_id[i]["file_path"])[:20]
    found = vector_store.search(repo_id, embed_query(query), top=20, query=query)
    vector_ids = [m["id"] for m in found]
    return [by_id[i] for i in rrf([keyword_ids, vector_ids], top=top) if i in by_id]
