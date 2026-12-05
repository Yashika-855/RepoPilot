# RepoPilot

Autonomous AI codebase assistant: Agentic RAG + multi-agent code analysis.

## Setup
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
```

Run the backend and frontend in two separate terminals:

```bash
# Terminal 1 (Backend API)
uvicorn backend.main:app --reload
```

```bash
# Terminal 2 (Streamlit UI)
streamlit run frontend/app.py
```
