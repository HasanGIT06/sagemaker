from feature_engineering.feature_engineering import feature_engineering
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# ── Auto-train model if pkl is missing ────────────────────────────────────────
PKL_PATH = Path("artifacts/model.pkl")

if not PKL_PATH.exists():
    print(f"No model found – training pipeline and saving to {PKL_PATH}...")
    from pipelinee import run_pipeline
    run_pipeline()

# ── Load model ────────────────────────────────────────────────────────────────
model = joblib.load(PKL_PATH)

app = FastAPI(title="Spaceship Titanic Prediction API")

TARGET = {0: "FALSE", 1: "TRUE"}

class Passenger(BaseModel):
    PassengerId     : str = "0001_01"
    HomePlanet      : str = "Europa"
    CryoSleep       : bool = True
    Cabin           : str = "B/0/P"
    Destination     : str = "PSO J318.5-22"
    VIP             : bool = False
    Age             : float = 19
    RoomService     : float = 7000
    FoodCourt       : float = 15000
    ShoppingMall    : float = 12000
    Spa             : float = 10000
    VRDeck          : float = 12000
    Name            : str = "Maham Ofracculy"

@app.get("/")
def root():
    return {"message": "Welcome to the Spaceship Titanic ML Model API"}

@app.post("/predict")
def predict(passenger: Passenger):
    try:
        data = passenger.model_dump()
        df = pd.DataFrame([data])
        df = feature_engineering(df)
        pred = model.predict(df)[0]
        return {"prediction": int(pred)}

    except Exception as e:
        return {"error": str(e)}