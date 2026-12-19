import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))  # so "import helpers" works however the app starts
import helpers  # noqa: E402

load_dotenv()
API = os.getenv("BACKEND_URL", "http://localhost:8000")
SEVERITY = {"high": ":red[**HIGH**]", "medium": ":orange[**MEDIUM**]", "low": ":blue[**LOW**]"}

st.set_page_config(page_title="RepoPilot", layout="wide")
ss = st.session_state
ss.setdefault("repo", None)      # summary returned by /ingest
ss.setdefault("history", [])     # chat results
ss.setdefault("scans", {})       # latest Bugs / Review results
ss.setdefault("latest", None)    # result shown in the Report tab
ss.setdefault("arch", {})        # cached import-graph pages


def call(method, path, body=None):
    """Call the backend. Show a friendly message and return None on any failure."""
    try:
        response = requests.request(method, f"{API}{path}", json=body, timeout=600)
    except requests.ConnectionError:
        st.error(f"Cannot reach the backend at {API}. Start it with: uvicorn backend.main:app --reload")
        return None
    except requests.Timeout:
        st.error("The backend took too long to answer. Try a smaller repository or a shorter question.")
        return None
    except requests.RequestException:
        st.error("Could not talk to the backend.")
        return None
    try:
        payload = response.json()
    except ValueError:
        st.error("The backend sent a reply that could not be read.")
        return None
    if not response.ok:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        st.error(detail if isinstance(detail, str) else "The request was rejected.")
        return None
    return payload


def run_question(question, task_type=None):
    body = {"repo_id": ss.repo["repo_id"], "question": question}
    if task_type:
        body["task_type"] = task_type
    data = call("POST", "/ask", body)
    if not data:
        return None
    report = call("POST", "/report", {
        "repo_id": ss.repo["repo_id"], "question": question, "task_type": data.get("task_type"),
        "verified_findings": data["verified_findings"], "unverified": data["unverified"],
    })
    record = {"question": question, "data": data, "report": report["report"] if report else None}
    ss.latest = record
    return record


def show_page(html, height):
    """Show a self-contained HTML page. st.components.v1.html is being removed, so prefer st.iframe."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)


def show_code(ref, code, language):
    st.markdown(f"[Open on GitHub]({helpers.github_link(ss.repo, ref)})")
    st.html(helpers.code_html(code, language, ref["start_line"]))


def show_citation(c):
    with st.expander(f"{c['file_path']}:{c['start_line']}-{c['end_line']}"):
        show_code(c, c["code"], c.get("language"))


def show_unverified(data):
    items = data.get("unverified", [])
    if items:
        with st.expander(f"{len(items)} item(s) could not be verified and were left out"):
            for u in items:
                st.markdown(f"- {u.get('text') or u.get('description') or ''} *({u.get('reason', 'unverified')})*")


def show_findings(record, kind, empty_text):
    data = record["data"]
    items = [f for f in data["verified_findings"] if f["kind"] == kind]
    chunks = {(c["file_path"], c["start_line"], c["end_line"]): c for c in data["citations"]}
    if not items:
        st.info(empty_text)
    for f in items:
        with st.container(border=True):
            st.markdown(f"{SEVERITY.get(f['severity'], f['severity'])}  {f['description']}")
            st.caption("Evidence")
            st.code(f["evidence"], language=None)
            st.markdown(f"**Fix:** {f['fix']}")
            st.caption(f"Confidence {round(float(f.get('confidence', 0)) * 100)}%")
            for ref in f["references"]:
                chunk = chunks.get((ref["file_path"], ref["start_line"], ref["end_line"]))
                with st.expander(f"Code: {ref['file_path']}:{ref['start_line']}-{ref['end_line']}"):
                    if chunk:
                        show_code(ref, chunk["code"], chunk.get("language"))
                    else:
                        st.markdown(f"[Open on GitHub]({helpers.github_link(ss.repo, ref)})")
    show_unverified(data)


def scan_tab(task_type, title, button, prompt, kinds):
    focus = st.text_input("Focus (optional)", key=f"focus_{task_type}",
                          placeholder="e.g. the load_models function, or app.py")
    if st.button(button, key=f"scan_{task_type}"):
        question = f"{prompt} {focus.strip()}" if focus.strip() else f"{prompt} this repository"
        with st.spinner("The agents are reading the code..."):
            record = run_question(question, task_type)
        if record:
            ss.scans[task_type] = record
    record = ss.scans.get(task_type)
    if not record:
        st.info(f"Press the button to {title}. This uses several model calls, so use it when you need it.")
        return
    st.caption(f"Request: {record['question']}")
    for kind, heading, empty in kinds:
        if heading:
            st.subheader(heading)
        show_findings(record, kind, empty)


def architecture_tab():
    repo = ss.repo
    c1, c2, c3 = st.columns(3)
    c1.metric("Files indexed", repo["file_count"])
    c2.metric("Code chunks", repo["chunk_count"])
    c3.metric("Languages", len(repo["languages"]))
    if repo["entry_points"]:
        st.markdown("**Entry points:** " + ", ".join(f"`{p}`" for p in repo["entry_points"]))
    if repo["dependencies"]:
        with st.expander("Declared dependencies"):
            for lang, deps in repo["dependencies"].items():
                st.markdown(f"**{lang}:** " + ", ".join(f"`{d}`" for d in deps))
    st.subheader("File tree")
    lines = helpers.tree_lines(repo["file_tree"])
    st.code("\n".join(lines), language=None, height=400 if len(lines) > 20 else "content")
    st.subheader("Import graph")
    page = ss.arch.get(repo["repo_id"])
    if page is None:
        graph = call("GET", f"/graph/{repo['repo_id']}")
        if graph is None:
            return
        html = helpers.graph_html(graph["edges"]) if graph["edges"] else None
        page = ss.arch[repo["repo_id"]] = {"html": html, "external": graph["external"]}
    if page["html"] is None:
        st.info("No imports between files of this repository were found.")
    else:
        html, shown, total = page["html"]
        show_page(html, 620)
        st.caption(f"Showing {shown} of {total} files that take part in imports. Arrows point to the imported file.")
    if page["external"]:
        with st.expander("External packages used"):
            st.write(", ".join(page["external"]))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("RepoPilot")
    url = st.text_input("GitHub repository URL", placeholder="https://github.com/owner/repo")
    if st.button("Analyze", type="primary"):
        if not url.strip():
            st.warning("Paste a GitHub repository URL first.")
        else:
            ss.repo, ss.history, ss.scans, ss.latest, ss.arch = None, [], {}, None, {}
            with st.status("Analyzing repository...", expanded=True) as status:
                st.write("Downloading, parsing and indexing. The first run also downloads the "
                         "embedding model, so it can take a few minutes.")
                data = call("POST", "/ingest", {"repo_url": url.strip()})
                if data:
                    ss.repo = data
                    status.update(label="Repository indexed", state="complete", expanded=False)
                else:
                    status.update(label="Analysis failed", state="error")
    if ss.repo:
        st.divider()
        st.markdown(f"**{ss.repo['owner']}/{ss.repo['repo']}**")
        st.caption(f"commit {ss.repo['sha'][:7]} · {ss.repo['file_count']} files · {ss.repo['chunk_count']} chunks")
        if ss.repo["languages"]:
            st.caption("Lines of code by language")
            st.bar_chart(pd.DataFrame({"lines": ss.repo["languages"]}), horizontal=True)

# ------------------------------------------------------------------- main
if not ss.repo:
    st.title("RepoPilot")
    st.write("Ask questions about any public GitHub repository, find bugs and get a report. "
             "Every answer is checked against the real source lines.")
    st.markdown("1. Paste a repository URL in the sidebar and press **Analyze**.\n"
                "2. Ask a question in the **Chat** tab, or scan for bugs in the **Bugs** tab.\n"
                "3. Download the **Report** when you are done.")
    st.stop()

question = st.chat_input("Ask about the code")
if question:
    with st.spinner("The agents are reading the code..."):
        record = run_question(question)
    if record:
        ss.history.append(record)

chat, arch, bugs, review, report = st.tabs(["Chat", "Architecture", "Bugs", "Review", "Report"])

with chat:
    if not ss.history:
        st.info("Ask a question in the box at the bottom, for example: *Where is authentication implemented?*")
    for record in ss.history:
        st.chat_message("user").write(record["question"])
        with st.chat_message("assistant"):
            st.write(record["data"]["answer"])
            for c in record["data"]["citations"]:
                show_citation(c)
            show_unverified(record["data"])

with arch:
    architecture_tab()

with bugs:
    scan_tab("bug_scan", "scan for bugs", "Scan for bugs", "Find bugs in",
             [("bug", None, "No verified bugs were found in the code that was read.")])

with review:
    scan_tab("review", "review the code", "Review code", "Review and suggest improvements for",
             [("review", "Improvements", "No verified suggestions were found in the code that was read."),
              ("bug", "Bugs noticed during the review", "No verified bugs were found.")])

with report:
    record = ss.latest
    if not record:
        st.info("Ask a question or run a scan first. The report for the latest result appears here.")
    elif not record["report"]:
        st.warning("The report could not be built for the latest result.")
    else:
        st.caption(f"Report for: {record['question']}")
        st.download_button("Download report (.md)", record["report"],
                           file_name=f"repopilot-report-{ss.repo['repo']}.md", mime="text/markdown")
        st.markdown(record["report"])
