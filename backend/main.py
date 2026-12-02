from fastapi import FastAPI

app = FastAPI(title="RepoPilot")


@app.get("/health")
def health():
    return {"status": "ok"}
