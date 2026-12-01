"""Task 6.3: FastAPI deployment mock-up serving the trained traffic prediction models."""

import json
import logging
import os
import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = {"Rain", "Snow", "Thunderstorm", "Squall", "Fog", "Mist"}
LOW_VIS_WEATHER = {"Fog", "Mist", "Haze", "Smoke"}

BASE_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_artifacts():
    rf_reg = joblib.load(os.path.join(MODELS_DIR, "rf_regressor_v2.joblib"))
    rf_clf = joblib.load(os.path.join(MODELS_DIR, "rf_classifier_v2.joblib"))
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return rf_reg, rf_clf, meta


def run_inference(payload: dict) -> dict:
    """Validate input fields, engineer model features, and return traffic & risk predictions."""
    rf_reg, rf_clf, meta = load_artifacts()

    hour = int(payload.get("hour", 8))
    day_of_week = int(payload.get("day_of_week", 2))
    is_holiday = int(payload.get("is_holiday", 0))
    temp_k = float(payload.get("temp_k", 285.0))
    clouds_all = float(payload.get("clouds_all", 40.0))
    rain_1h = float(payload.get("rain_1h", 0.0))
    snow_1h = float(payload.get("snow_1h", 0.0))
    weather_main = str(payload.get("weather_main", "Clear"))

    is_weekend = 1 if day_of_week >= 5 else 0
    w_code = meta["weather_map"].get(weather_main, 0)
    is_severe = 1 if weather_main in SEVERE_WEATHER else 0
    is_low_vis = 1 if weather_main in LOW_VIS_WEATHER else 0
    temp_scaled = (temp_k - meta["temp_mean"]) / meta["temp_std"]
    clouds_norm = np.clip(clouds_all / 100.0, 0.0, 1.0)

    row = pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "dow_sin": np.sin(2 * np.pi * day_of_week / 7.0),
        "dow_cos": np.cos(2 * np.pi * day_of_week / 7.0),
        "is_holiday": is_holiday,
        "temp_scaled": temp_scaled,
        "clouds_norm": clouds_norm,
        "rain_1h": rain_1h,
        "snow_1h": snow_1h,
        "weather_main_code": w_code,
        "is_severe_weather": is_severe,
        "is_low_visibility": is_low_vis,
    }])[meta["feature_cols"]]

    pred_volume = float(rf_reg.predict(row)[0])
    risk_prob = float(rf_clf.predict_proba(row)[0][1])

    if pred_volume <= meta["q1"]:
        cong_cat = "Low"
    elif pred_volume <= meta["q2"]:
        cong_cat = "Medium"
    elif pred_volume <= meta["q3"]:
        cong_cat = "High"
    else:
        cong_cat = "Severe"

    response = {
        "model_version": "v2.0-random-forest",
        "predicted_traffic_volume": round(pred_volume, 1),
        "predicted_congestion_category": cong_cat,
        "proxy_high_risk_probability": round(risk_prob, 4),
        "proxy_high_risk_label": int(risk_prob >= 0.5),
    }
    logger.info("Inference request served: input=%s -> output=%s", payload, response)
    return response


try:
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Smart City Traffic Intelligence API", version="2.0")

    class TrafficRequest(BaseModel):
        hour: int = 16
        day_of_week: int = 2
        is_holiday: int = 0
        temp_k: float = 288.0
        clouds_all: float = 40.0
        rain_1h: float = 0.0
        snow_1h: float = 0.0
        weather_main: str = "Clouds"

    @app.get("/health")
    def health_check():
        return {"status": "healthy", "model_version": "v2.0-random-forest"}

    @app.post("/predict")
    def predict_endpoint(req: TrafficRequest):
        return run_inference(req.model_dump())

except ImportError:
    app = None
