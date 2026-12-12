"""Repository agent: pick likely files from names, symbols and import-graph neighbours.

No model call. Reads data/repos/{repo_id}.chunks.json and .graph.json.
"""

import json
from pathlib import Path

from backend.retrieval import code_graph
from backend.retrieval.bm25 import tokenize

MAX_FILES = 15
SEED_FILES = 3  # best matches whose graph neighbours are also added
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "code", "does", "do", "file",
    "files", "for", "from", "how", "in", "is", "it", "of", "on", "or", "repo", "that",
    "the", "this", "to", "what", "where", "which", "with", "work", "works",
}


def _load(repo_id: str):
    data = Path("data/repos")
    chunks = json.loads((data / f"{repo_id}.chunks.json").read_text(encoding="utf-8"))
    graph_path = data / f"{repo_id}.graph.json"
    graph = code_graph.load_graph(graph_path) if graph_path.exists() else None
    return chunks, graph


def score_files(query: str, chunks: list[dict]) -> dict[str, float]:
    words = {w for w in tokenize(query) if w not in STOPWORDS}
    symbols: dict[str, set[str]] = {}
    for c in chunks:
        symbols.setdefault(c["file_path"], set()).update(tokenize(c.get("symbol_name") or ""))
    scores = {}
    for path, symbol_words in symbols.items():
        path_words = set(tokenize(path))
        score = 3 * len(words & path_words) + 2 * len(words & symbol_words)
        if score:
            scores[path] = score
    return scores


def run(state: dict) -> dict:
    chunks, graph = _load(state["repo_id"])
    scores = score_files(state["query"], chunks)
    ranked = sorted(scores, key=lambda p: (-scores[p], p))
    focus = ranked[:MAX_FILES]
    if graph is not None:
        for path in ranked[:SEED_FILES]:
            for other in code_graph.neighbors(graph, path):
                if len(focus) >= MAX_FILES:
                    break
                if other not in focus:
                    focus.append(other)
    return {"focus_files": focus}
