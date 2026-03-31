from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Proyecto Banca IA API", version="0.1.0")


class PredictRequest(BaseModel):
    rows: list[dict]


MODEL_PATH = Path("models/model.joblib")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, list[float]]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Model file not found")

    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame(payload.rows)
    preds = model.predict(frame)
    return {"predictions": [float(p) for p in preds]}
