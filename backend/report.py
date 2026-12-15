"""Build a developer report (Markdown) from the result of /ask. No model calls."""

import re
from collections import Counter
from urllib.parse import quote

EXPLAIN_TASKS = {"qa", "architecture", "dependency"}
BUG_TASKS = {"bug_scan", "review"}


def parse_repo_id(repo_id: str) -> tuple[str, str, str]:
    """repo_id is {owner}__{repo}__{short_sha}. GitHub owners cannot contain underscores."""
    owner, rest = repo_id.split("__", 1)
    repo, sha = rest.rsplit("__", 1)
    return owner, repo, sha


def ref_label(ref: dict) -> str:
    return f"{ref['file_path']}:{ref['start_line']}-{ref['end_line']}"


def ref_link(repo_id: str, ref: dict) -> str:
    owner, repo, sha = parse_repo_id(repo_id)
    path = quote(ref["file_path"], safe="/")
    return (f"https://github.com/{owner}/{repo}/blob/{sha}/{path}"
            f"#L{ref['start_line']}-L{ref['end_line']}")


def refs_md(repo_id: str, refs: list[dict]) -> str:
    return ", ".join(f"[`{ref_label(r)}`]({ref_link(repo_id, r)})" for r in refs)


def one_line(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def code(text: str) -> str:
    return "`" + one_line(text).replace("`", "'") + "`"


def build_report(result: dict) -> str:
    repo_id = result["repo_id"]
    task = result.get("task_type") or "qa"
    verified = result.get("verified_findings", [])
    unverified = result.get("unverified", [])
    steps = [f for f in verified if f.get("kind") == "explanation"]
    bugs = [f for f in verified if f.get("kind") == "bug"]
    reviews = [f for f in verified if f.get("kind") == "review"]
    owner, repo, sha = parse_repo_id(repo_id)

    out = [
        "# RepoPilot report",
        "",
        f"**Repository:** [{owner}/{repo}](https://github.com/{owner}/{repo}/tree/{sha}) (commit `{sha}`)  ",
        f"**Question:** {one_line(result.get('question'))}  ",
        f"**Task type:** {task}",
        "",
        "## Summary",
        "",
        f"- {len(verified)} finding(s) verified against the source code.",
        f"- {len(unverified)} item(s) could not be verified and are listed separately.",
    ]
    files = Counter(r["file_path"] for f in verified for r in f.get("references", []))
    out.append(f"- {len(files)} file(s) referenced.")
    out.append("")

    if task in EXPLAIN_TASKS:
        out += ["## Explanation", ""]
        if steps:
            for i, s in enumerate(steps, 1):
                out.append(f"{i}. {one_line(s['text'])} {refs_md(repo_id, s['references'])}")
        else:
            out.append("Not found in the retrieved code.")
        out.append("")

    if files:
        out += ["## Key files", ""]
        out += [f"- `{path}` ({n} reference{'s' if n != 1 else ''})" for path, n in files.most_common()]
        out.append("")

    def findings_section(title, items, empty):
        out.extend([f"## {title}", ""])
        if not items:
            out.append(empty)
        for f in items:
            out.append(f"- **[{f.get('severity', '?')}]** {one_line(f['description'])} "
                       f"{refs_md(repo_id, f['references'])}")
            out.append(f"  - Evidence: {code(f['evidence'])}")
            out.append(f"  - Fix: {one_line(f.get('fix'))}")
            out.append(f"  - Confidence: {round(float(f.get('confidence', 0)) * 100)}%")
        out.append("")

    if task in BUG_TASKS:
        findings_section("Bugs", bugs, "No verified bugs found in the retrieved code.")
    if task == "review":
        findings_section("Improvements", reviews, "No verified suggestions found in the retrieved code.")

    if unverified:
        out += ["## Unverified items", "",
                "These were produced by the model but could not be confirmed in the code. Do not rely on them.", ""]
        for u in unverified:
            claim = u.get("text") or u.get("description") or ""
            out.append(f"- ({u.get('kind', 'item')}) {one_line(claim)} - *{u.get('reason', 'unverified')}*")
        out.append("")

    return "\n".join(out).rstrip() + "\n"
