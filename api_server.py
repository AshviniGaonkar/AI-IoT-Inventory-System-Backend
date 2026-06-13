"""
FastAPI server for fruit/vegetable detection results.

Run:
    & ".venv/Scripts/python.exe" -m uvicorn api_server:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /detect   — ML script sends detection results here (called on SPACE press)
    GET  /latest   — Flutter app polls this for current detection
    GET  /history  — Flutter app fetches all past detections

Weight is in grams (integer). Item names are Title Case (e.g. "Tomato", "Apple").
"""

import json
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime

app = FastAPI(title="Fruit Detection API")

HISTORY_FILE = Path("detections.json")

# Load existing history from file on startup
if HISTORY_FILE.exists():
    detection_history = json.loads(HISTORY_FILE.read_text())
else:
    detection_history = []

# In-memory storage (resets when server restarts)
latest = detection_history[-1] if detection_history else {
    "item": None,
    "weight": None,
    "confidence": None,
    "timestamp": None,
}


class Detection(BaseModel):
    item: str        # Title Case, e.g. "Tomato"
    weight: int      # grams, e.g. 450
    confidence: float  # 0.0 to 1.0


@app.post("/detect")
def post_detection(data: Detection):
    entry = {
        "item": data.item,
        "weight": data.weight,
        "confidence": data.confidence,
        "timestamp": datetime.now().isoformat(),
    }
    latest.update(entry)
    detection_history.append(entry)
    HISTORY_FILE.write_text(json.dumps(detection_history, indent=2))
    return {"status": "ok"}


@app.get("/latest")
def get_latest():
    return latest


@app.get("/history")
def get_history():
    return detection_history
