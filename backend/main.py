from dotenv import load_dotenv

load_dotenv()

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")

from fastapi import FastAPI  # noqa: E402

from backend.api.routes import router  # noqa: E402

app = FastAPI(title="RepoPilot")
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok"}