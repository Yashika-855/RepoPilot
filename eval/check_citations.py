"""Check citations one at a time: python -m eval.check_citations

Shows each claim with the cited code and saves your y/n in the sheet.
Stops after 30 checked rows. Press q to stop early; rerun to continue.
"""

import csv
import glob
import json
from pathlib import Path

TARGET = 30
MARK = "supports (y/n)"


def cited_code(folder, reference):
    path, lines = reference.rsplit(":", 1)
    start, end = (int(n) for n in lines.split("-"))
    text = (folder / path).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(f"{n:5}  {text[n - 1]}" for n in range(start, min(end, len(text)) + 1))


def main():
    sheets = glob.glob("eval/results/*/citations_to_check.csv")
    if len(sheets) != 1:
        raise SystemExit(f"Expected one citation sheet, found: {sheets}")
    with open(sheets[0], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    folders = {}
    for q in json.loads(Path("eval/questions.json").read_text(encoding="utf-8")):
        owner, repo = q["repo_url"].rstrip("/").split("/")[-2:]
        folders[q["question"]] = Path("data/repos") / f"{owner}__{repo}__{q['sha'][:7]}"

    for row in rows:
        done = sum(r[MARK].strip().lower() in ("y", "n") for r in rows)
        if done >= TARGET:
            break
        if row[MARK].strip().lower() in ("y", "n"):
            continue
        print("\n" + "=" * 70)
        print(f"Row {done + 1} of {TARGET}\n\nQUESTION: {row['question']}")
        print(f"FILE:     {row['reference']}\n")
        print(cited_code(folders[row["question"]], row["reference"]))
        print(f"\nCLAIM: {row['claim']}")
        answer = ""
        while answer not in ("y", "n", "q"):
            answer = input("\nDo these lines show the whole claim? (y/n, q to stop): ").strip().lower()
        if answer == "q":
            break
        row[MARK] = answer
        with open(sheets[0], "w", encoding="utf-8-sig", newline="") as f:  # save every answer
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    marks = [r[MARK].strip().lower() for r in rows]
    print(f"\nChecked {marks.count('y') + marks.count('n')} rows: {marks.count('y')} yes, {marks.count('n')} no.")


if __name__ == "__main__":
    main()
