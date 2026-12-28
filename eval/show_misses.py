"""Show what search returned for the missed questions: python -m eval.show_misses"""

import json
from pathlib import Path

from eval.run_eval import QUESTIONS, TOP, hybrid_search, index

rows = json.loads(Path("eval/results/retrieval.json").read_text(encoding="utf-8"))
for q in json.loads(QUESTIONS.read_text(encoding="utf-8")):
    if rows.get(q["question"], {}).get("hybrid") is False:
        print(f"\n{q['question']}\n  expected: {q['expected_files']}")
        for c in hybrid_search(index(q), q["question"], top=TOP):
            print(f"  got: {c['file_path']}:{c['start_line']} {c['symbol_name']}")
