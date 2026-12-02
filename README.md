# RepoPilot

Autonomous AI codebase assistant: Agentic RAG + multi-agent code analysis.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
uvicorn backend.main:app --reload
streamlit run frontend/app.py
```
