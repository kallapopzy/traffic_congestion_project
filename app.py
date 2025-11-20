# app.py
from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="Traffic Congestion Quick")

sc = joblib.load('scaler.joblib')
model = joblib.load('model.joblib')

class Input(BaseModel):
    vehicle_count: float
    avg_speed: float
    occupancy: float
    hour: int
    dow: int
    vc_lag_1: float
    vc_lag_2: float
    vc_roll_3: float

@app.post("/predict")
def predict(inp: Input):
    feat = [
        inp.vehicle_count, inp.avg_speed, inp.occupancy,
        np.sin(2*np.pi*inp.hour/24), np.cos(2*np.pi*inp.hour/24),
        inp.dow, inp.vc_lag_1, inp.vc_lag_2, inp.vc_roll_3
    ]
    Xs = sc['scaler'].transform([feat])
    pred = model.predict(Xs)[0]
    return {"prediction_15min": float(pred)}
