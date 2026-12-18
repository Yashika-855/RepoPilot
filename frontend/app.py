import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("BACKEND_URL", "http://localhost:8000")


def post(path, body):
    try:
        response = requests.post(f"{API}{path}", json=body, timeout=600)
        if response.ok:
            return response.json()
        st.error(response.json().get("detail", "Request failed"))
    except (requests.RequestException, ValueError):
        st.error("Could not get a valid reply from the backend.")


def show_last():
    """Draw the latest answer from session state, so a button click does not wipe it."""
    last = st.session_state.get("last")
    if not last:
        return
    data = last["data"]
    st.chat_message("user").write(last["question"])
    st.chat_message("assistant").write(data["answer"])
    for c in data["citations"]:
        with st.expander(f"{c['file_path']}:{c['start_line']}-{c['end_line']}"):
            st.code(c["code"], language=c["language"])
    if last["report"]:
        repo_name = st.session_state.repo_id.split("__")[1]
        st.download_button("Download report", last["report"],
                           file_name=f"repopilot-report-{repo_name}.md", mime="text/markdown")


st.set_page_config(page_title="RepoPilot", layout="wide")
st.title("RepoPilot")
url = st.text_input("GitHub repository URL")

if st.button("Analyze") and url:
    st.session_state.pop("repo_id", None)
    st.session_state.pop("last", None)
    with st.spinner("Indexing..."):
        data = post("/ingest", {"repo_url": url})
    if data:
        st.session_state.repo_id = data["repo_id"]
        st.success(f"Indexed {data['chunk_count']} chunks")

question = st.chat_input("Ask about the code")
if question and "repo_id" not in st.session_state:
    st.warning("Analyze a repository first.")
elif question:
    st.session_state.pop("last", None)
    with st.spinner("Searching..."):
        data = post("/ask", {"repo_id": st.session_state.repo_id, "question": question})
    if data:
        result = post("/report", {
            "repo_id": st.session_state.repo_id,
            "question": question,
            "task_type": data.get("task_type"),
            "verified_findings": data["verified_findings"],
            "unverified": data["unverified"],
        })
        st.session_state.last = {"question": question, "data": data,
                                 "report": result["report"] if result else None}

show_last()
