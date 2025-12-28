from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd

app = FastAPI()

model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")

THRESHOLD = 0.35

FEATURE_ORDER = [
    "Time","V1","V2","V3","V4","V5","V6","V7","V8","V9",
    "V10","V11","V12","V13","V14","V15","V16","V17","V18","V19",
    "V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"
]

@app.post("/predict")
def predict(data: dict):
    # Convert input JSON to DataFrame with correct feature names
    df = pd.DataFrame([data], columns=FEATURE_ORDER)

    # Scale Amount
    df["Amount"] = scaler.transform(df[["Amount"]])

    # Predict probability
    prob = model.predict_proba(df)[0][1]

    return {
        "fraud_probability": float(prob),
        "is_fraud": bool(prob >= THRESHOLD)
    }