"""Plant 5 known bugs in a copy of itsdangerous and see how many RepoPilot finds.

    python -m eval.bug_test

The planted code is only read, never run. Rerun after a limit; finished scans are kept.
Delete data/repos/planted* and bugs.json to start over (do this after changing a prompt).
"""

import json
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv()

from backend.api.routes import AskRequest, ask
from backend.ingestion.file_filter import analyze_repository_files
from backend.ingestion.indexer import index_repository
from backend.llm.gemini import model_name

SOURCE = Path("data/repos/pallets__itsdangerous__672971d")
TARGET = Path("data/repos/planted")
OUT = Path("eval/results") / model_name().replace("/", "_")
SRC = "src/itsdangerous/"

# (file, line, original text, planted text, what is wrong)
BUGS = [
    ("signer.py", 28, "return hmac.compare_digest(sig, self.get_signature(key, value))",
     "return sig == self.get_signature(key, value)", "signature compared with ==, open to timing attacks"),
    ("signer.py", 251, "signed_value.rsplit(self.sep, 1)", "signed_value.split(self.sep, 1)",
     "splits at the first separator instead of the last"),
    ("timed.py", 141, "if age > max_age:", "if age < max_age:", "expiry check is reversed"),
    ("encoding.py", 33, "(-len(string) % 4)", "(len(string) % 4)", "wrong base64 padding length"),
    ("encoding.py", 50, '.lstrip(b"\\x00")', '.rstrip(b"\\x00")', "strips zero bytes from the wrong end"),
]


def plant():
    if Path("data/repos/planted.indexed").exists():
        return
    if TARGET.exists():
        shutil.rmtree(TARGET)
    shutil.copytree(SOURCE, TARGET)
    for name, line, old, new, _ in BUGS:
        path = TARGET / SRC / name
        lines = path.read_text(encoding="utf-8").split("\n")
        assert old in lines[line - 1], f"{name}:{line} is not the expected code"
        lines[line - 1] = lines[line - 1].replace(old, new)
        path.write_text("\n".join(lines), encoding="utf-8")
    index_repository("planted", TARGET, analyze_repository_files(TARGET))


def main():
    plant()
    OUT.mkdir(parents=True, exist_ok=True)
    saved = OUT / "bugs.json"
    scans = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    for name in dict.fromkeys(b[0] for b in BUGS):
        if name in scans:
            continue
        print("Scanning", name)
        try:
            result = ask(AskRequest(repo_id="planted", task_type="bug_scan",
                                    question=f"Find bugs in {SRC}{name}"))
        except HTTPException as error:
            raise SystemExit(f"Stopped: {error.detail} Rerun later.")
        if any(f.get("reason", "").startswith("claim check unavailable") for f in result["unverified"]):
            raise SystemExit("Model unavailable. Rerun later.")
        scans[name] = result["verified_findings"]
        saved.write_text(json.dumps(scans, indent=2), encoding="utf-8")

    findings = {}  # the same finding can come from two scans; count it once
    for items in scans.values():
        for f in items:
            r = f["references"][0]
            findings[(r["file_path"], r["start_line"], r["end_line"], f["description"])] = f

    found, matched = 0, set()
    for name, line, _, new, what in BUGS:
        print(f"\n{'=' * 70}\nPLANTED: {what}\n         {name}:{line}  ->  {new}")
        near = [k for k in findings if k[0] == SRC + name and k[1] <= line <= k[2] and k not in matched]
        hit = False
        for key in near:
            print(f"\nFINDING: {key[3]}")
            answer = ""
            while answer not in ("y", "n"):
                answer = input("Does this describe the planted bug? (y/n): ").strip().lower()
            if answer == "y":
                matched.add(key)
                hit = True
                break
        print("FOUND" if hit else "MISSED")
        found += hit

    others = [k for k in findings if k not in matched]
    text = (f"Model: {model_name()}\n\nPlanted bugs found: {found}/{len(BUGS)}\n"
            f"Other verified findings (check each for false alarms): {len(others)}\n\n"
            + "".join(f"- {k[0]}:{k[1]}-{k[2]} {k[3]}\n" for k in others))
    (OUT / "bugs.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
