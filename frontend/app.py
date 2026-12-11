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


st.set_page_config(page_title="RepoPilot", layout="wide")
st.title("RepoPilot")
url = st.text_input("GitHub repository URL")

if st.button("Analyze") and url:
    st.session_state.pop("repo_id", None)
    with st.spinner("Indexing..."):
        data = post("/ingest", {"repo_url": url})
    if data:
        st.session_state.repo_id = data["repo_id"]
        st.success(f"Indexed {data['chunk_count']} chunks")

question = st.chat_input("Ask about the code")
if question and "repo_id" not in st.session_state:
    st.warning("Analyze a repository first.")
elif question:
    st.chat_message("user").write(question)
    with st.spinner("Searching..."):
        data = post("/ask", {"repo_id": st.session_state.repo_id, "question": question})
    if data:
        st.chat_message("assistant").write(data["answer"])
        for c in data["citations"]:
            with st.expander(f"{c['file_path']}:{c['start_line']}-{c['end_line']}"):
                st.code(c["code"], language=c["language"])
