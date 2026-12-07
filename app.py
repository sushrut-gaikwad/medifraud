"""Tiny backend: serves the website and stores investigator decisions.

Run:  uvicorn app:app --reload      (then open http://127.0.0.1:8000)
"""
import csv
import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
FEEDBACK = ROOT / "data" / "feedback.csv"
FIELDS = ["timestamp", "provider", "decision", "risk"]
lock = threading.Lock()
app = FastAPI(title="Health insurance fraud detection")


@app.middleware("http")
async def always_check_for_updates(request, call_next):
    """Without this, browsers may keep showing old JSON after new results are imported."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


class Feedback(BaseModel):
    provider: str = Field(pattern=r"^PRV[A-Z0-9_]{1,20}$")
    decision: Literal["confirm_fraud", "clear"]
    risk: float = Field(ge=0, le=100)


@app.post("/api/feedback")
def add_feedback(item: Feedback) -> dict:
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **item.model_dump()}
    with lock:
        new = not FEEDBACK.exists()
        FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
        with open(FEEDBACK, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    return row


@app.get("/api/feedback")
def list_feedback() -> list:
    """Newest first."""
    with lock:
        if not FEEDBACK.exists():
            return []
        with open(FEEDBACK, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))[::-1]


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="site")
