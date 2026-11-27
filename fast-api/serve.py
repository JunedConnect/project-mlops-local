from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

# Runs once, when uvicorn imports this file, so the model is ready before any request.
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
model = mlflow.pyfunc.load_model("models:/housing-price-model@production")


# The 8 input columns the model was trained on (same names as the housing data).
class HouseFeatures(BaseModel):
    MedInc: float       # median income in the area (in $10,000s)
    HouseAge: float     # median age of houses
    AveRooms: float     # average rooms per household
    AveBedrms: float    # average bedrooms per household
    Population: float   # people living in the area
    AveOccup: float     # average people per household
    Latitude: float
    Longitude: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: HouseFeatures):
    # One row, with the same column names the model saw during training.
    row = pd.DataFrame([features.model_dump()])
    prediction = model.predict(row)
    # The price is in units of $100,000, so 2.5 means about $250,000.
    return {"prediction": float(prediction[0])}
