from fastapi import FastAPI
from pydantic import BaseModel
from joblib import load
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    "http://localhost:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load model and scaler
model = load('heart_disease_model.joblib')
scaler = load('scaler.joblib')

class PatientData(BaseModel):
    # Add all 13 features below, example names used (update to match dataset column order!)
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

@app.post("/predict/")
def predict(data: PatientData):
    features = np.array([[data.age, data.sex, data.cp, data.trestbps, data.chol,
                          data.fbs, data.restecg, data.thalach, data.exang,
                          data.oldpeak, data.slope, data.ca, data.thal]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    return {"heart_disease": int(prediction)}
