from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, pandas as pd
from src.data import ROOT

app = FastAPI(title="UNSW-NB15 intrusion detection")
model = joblib.load(ROOT / "models" / "pipeline.joblib")

class Flow(BaseModel):
    features: dict[str, float | str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(flow: Flow):
    try:
        proba = float(model.predict_proba(pd.DataFrame([flow.features]))[0, 1])
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"label": int(proba >= 0.5), "attack_probability": proba}