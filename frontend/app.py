import json
import os
import sys
import uuid
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))  # so "import helpers" works however the app starts
import helpers  # noqa: E402

load_dotenv()


def _backend_url():
    url = os.getenv("BACKEND_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets.get("BACKEND_URL", "")).strip()
        except Exception:
            url = ""
    return (url or "http://localhost:8000").rstrip("/")


API = _backend_url()
SEVERITY = {"high": ":red[**HIGH**]", "medium": ":orange[**MEDIUM**]", "low": ":blue[**LOW**]"}

st.set_page_config(page_title="RepoPilot", layout="wide")
ss = st.session_state
ss.setdefault("visitor", uuid.uuid4().hex)  # lets the backend count limits per visitor
ss.setdefault("repo", None)      # summary returned by /ingest
ss.setdefault("history", [])     # chat results
ss.setdefault("scans", {})       # latest Bugs / Review results
ss.setdefault("latest", None)    # result shown in the Report tab
ss.setdefault("arch", {})        # cached import-graph pages


def request_error(exc):
    """A plain-language message for a failed request."""
    if isinstance(exc, requests.ConnectionError):
        return f"Cannot reach the backend at {API}. Start it with: uvicorn backend.main:app --reload"
    if isinstance(exc, requests.Timeout):
        return "The backend took too long to answer. Try a smaller repository or a shorter question."
    return "Could not talk to the backend."


def rejected(response):
    """The message for a reply that is not OK. Never show raw server output."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else "The request was rejected."


def call(method, path, body=None):
    """Call the backend. Show a friendly message and return None on any failure."""
    try:
        response = requests.request(method, f"{API}{path}", json=body, timeout=600,
                                    headers={"X-Visitor-ID": ss.visitor})
    except requests.RequestException as exc:
        st.error(request_error(exc))
        return None
    try:
        payload = response.json()
    except ValueError:
        code = getattr(response, "status_code", "unknown")
        st.error(f"The backend returned HTTP {code} instead of JSON. Check BACKEND_URL and Render server logs.")
        return None
    if not response.ok:
        st.error(rejected(response))
        return None
    return payload


def ask_with_progress(body):
    """Call /ask/stream and show each agent as soon as it finishes. Returns the result or None."""
    data = None
    with st.status("The agents are reading the code...", expanded=True) as status:
        try:
            response = requests.request("POST", f"{API}/ask/stream", json=body, timeout=600, stream=True,
                                        headers={"X-Visitor-ID": ss.visitor})
        except requests.RequestException as exc:
            status.update(label="Could not reach the backend", state="error")
            st.error(request_error(exc))
            return None
        if not response.ok:
            status.update(label="The request was rejected", state="error")
            st.error(rejected(response))
            return None
        problem = None
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("event")
                if kind == "agent":
                    st.write(f"✓ **{event['agent']}** · {event['seconds']}s · {event['summary']}")
                elif kind == "cached":
                    st.write("✓ Answer found in the cache, so no agents had to run.")
                elif kind == "error":
                    problem = event.get("detail", "Something went wrong while answering.")
                elif kind == "result":
                    data = event["data"]
        except requests.RequestException:
            problem = "The connection to the backend was lost before an answer arrived."
        if data is None:
            status.update(label="No answer", state="error")
            st.error(problem or "The backend stopped before it sent an answer.")
            return None
        total = sum(t.get("seconds", 0) for t in data.get("trace", []))
        status.update(label="Done" + (f" in {total:.1f}s of agent time" if total else ""),
                      state="complete", expanded=False)
    return data


def show_trace(data):
    """The "How I got this" panel: which agents ran, how long they took and what they produced."""
    with st.expander("How I got this"):
        if data.get("from_cache"):
            st.caption("This question was asked before, so the saved answer was used. "
                       "The agents below ran for the first time it was asked.")
        trace = data.get("trace", [])
        if not trace:
            st.caption("No agent details are available for this answer.")
            return
        st.table(pd.DataFrame([{"Agent": t["agent"], "Seconds": f"{t['seconds']:.2f}", "What it produced": t["summary"]}
                               for t in trace]))
        extra = []
        if data.get("task_type"):
            extra.append(f"task type: {data['task_type']}")
        if data.get("retries"):
            extra.append(f"{data['retries']} retry(ies) with more code")
        st.caption(" · ".join(extra))


def run_question(question, task_type=None):
    body = {"repo_id": ss.repo["repo_id"], "question": question}
    if task_type:
        body["task_type"] = task_type
    data = ask_with_progress(body)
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
    focus = st.text_input("Focus (optional)", key=f"focus_{task_type}", max_chars=400,
                          placeholder="e.g. the load_models function, or app.py")
    if st.button(button, key=f"scan_{task_type}"):
        question = f"{prompt} {focus.strip()}" if focus.strip() else f"{prompt} this repository"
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
    show_trace(record["data"])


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

question = st.chat_input("Ask about the code", max_chars=500)
if question:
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
            show_trace(record["data"])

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
