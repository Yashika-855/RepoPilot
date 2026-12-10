"""Check the Phase 2 "Done when" list for one indexed repository.

Usage: python -m scripts.check_phase2 <repo_id> "token validation" [file_path]
"""

import json
import sys
from pathlib import Path

from backend.ingestion.indexer import embed_query
from backend.retrieval import code_graph, vector_store

repo_id, query = sys.argv[1], sys.argv[2]
base = Path("data") / "repos"
chunks = json.loads((base / f"{repo_id}.chunks.json").read_text(encoding="utf-8"))

wrong = 0
for c in chunks:
    text = (base / repo_id / c["file_path"]).read_bytes().decode("utf-8", "replace")
    wrong += "\n".join(text.split("\n")[c["start_line"] - 1:c["end_line"]]) != c["code"]
print(f"{len(chunks)} chunks, {wrong} with wrong line numbers")

print(f"\nTop results for: {query}")
for c in vector_store.search(repo_id, embed_query(query), top=5):
    print(f"  {c['file_path']}:{c['start_line']}-{c['end_line']}  {c['symbol_name']}")

if len(sys.argv) > 3:
    graph = code_graph.load_graph(base / f"{repo_id}.graph.json")
    path = sys.argv[3]
    print(f"\n{path}\n  imports: {code_graph.imports_of(graph, path)}")
    print(f"  imported by: {code_graph.imported_by(graph, path)}")
