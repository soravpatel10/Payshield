import joblib
import pandas as pd
from fastapi import FastAPI

model, columns = joblib.load("model.joblib")
app = FastAPI(title="PayShield")

@app.get("/predict")
def predict(amount: float, hour: int, distance: float, category: str = "grocery_pos"):
    row = pd.DataFrame(0.0, index=[0], columns=columns)
    row.loc[0, ["amount", "hour", "distance", "cat_" + category]] = [amount, hour, distance, 1]
    risk = float(model.predict_proba(row)[0, 1])
    return {"risk_percent": round(risk * 100, 1), "flagged": risk >= 0.5}

    from fastapi.responses import RedirectResponse

@app.get("/")
def home():
    return RedirectResponse("/docs")