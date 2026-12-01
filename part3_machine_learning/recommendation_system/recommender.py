"""Task 5: Practical Travel Timing Recommendation System for Westbound I-94."""

import argparse
import json
import logging
import os
import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = {"Rain", "Snow", "Thunderstorm", "Squall", "Fog", "Mist"}
LOW_VIS_WEATHER = {"Fog", "Mist", "Haze", "Smoke"}


def recommend_travel_window(
    day_type: str = "weekday",
    weather: str = "Clear",
    temp_c: float = 15.0,
    data_csv: str | None = None,
    models_dir: str | None = None,
) -> dict:
    """Generate a data- and model-backed travel timing recommendation in plain language."""
    base_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = data_csv or os.path.join(base_root, "data", "ml_traffic_dataset.csv")
    m_dir = models_dir or os.path.join(base_root, "models")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Prepared ML dataset not found at '{csv_path}'. Run main_part3.py first.")

    df = pd.read_csv(csv_path, keep_default_na=False)
    rf_reg = joblib.load(os.path.join(m_dir, "rf_regressor_v2.joblib"))
    rf_clf = joblib.load(os.path.join(m_dir, "rf_classifier_v2.joblib"))
    with open(os.path.join(m_dir, "model_metadata.json"), "r", encoding="utf-8") as mf:
        meta = json.load(mf)

    day_clean = day_type.strip().lower()
    if day_clean not in ("weekday", "weekend"):
        raise ValueError("day_type must be 'weekday' or 'weekend'.")

    valid_weathers = {w.lower(): w for w in meta["weather_map"].keys()}
    w_clean = weather.strip().lower()
    if w_clean not in valid_weathers:
        raise ValueError(f"Unknown weather '{weather}'. Choose from: {sorted(valid_weathers.values())}")
    weather_proper = valid_weathers[w_clean]

    is_weekend = 1 if day_clean == "weekend" else 0
    rep_dow = 5 if is_weekend == 1 else 2
    w_code = meta["weather_map"][weather_proper]
    is_sev = 1 if weather_proper in SEVERE_WEATHER else 0
    is_low_vis = 1 if weather_proper in LOW_VIS_WEATHER else 0
    temp_k = temp_c + 273.15
    temp_scaled = (temp_k - meta["temp_mean"]) / meta["temp_std"]

    candidate_hours = list(range(6, 23))
    rows = []
    for hr in candidate_hours:
        hist_sub = df[(df["is_weekend"] == is_weekend) & (df["hour"] == hr)]
        hist_weather_sub = hist_sub[hist_sub["weather_main"] == weather_proper]
        hist_mean = float(hist_weather_sub["traffic_volume"].mean()) if len(hist_weather_sub) >= 10 else float(hist_sub["traffic_volume"].mean())

        feat_row = pd.DataFrame([{
            "hour": hr,
            "day_of_week": rep_dow,
            "is_weekend": is_weekend,
            "hour_sin": np.sin(2 * np.pi * hr / 24.0),
            "hour_cos": np.cos(2 * np.pi * hr / 24.0),
            "dow_sin": np.sin(2 * np.pi * rep_dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * rep_dow / 7.0),
            "is_holiday": 0,
            "temp_scaled": temp_scaled,
            "clouds_norm": 0.1 if weather_proper == "Clear" else 0.75,
            "rain_1h": 1.5 if weather_proper == "Rain" else 0.0,
            "snow_1h": 0.5 if weather_proper == "Snow" else 0.0,
            "weather_main_code": w_code,
            "is_severe_weather": is_sev,
            "is_low_visibility": is_low_vis,
        }])[meta["feature_cols"]]

        pred_vol = float(rf_reg.predict(feat_row)[0])
        risk_prob = float(rf_clf.predict_proba(feat_row)[0][1])
        combined_score = 0.5 * hist_mean + 0.5 * pred_vol

        rows.append({
            "hour": hr,
            "window": f"{hr:02d}:00-{hr + 1:02d}:00",
            "historical_avg": round(hist_mean, 1),
            "predicted_volume": round(pred_vol, 1),
            "proxy_risk_prob": round(risk_prob, 4),
            "score": combined_score,
        })

    ranked = sorted(rows, key=lambda r: r["score"])
    best = ranked[0]
    midday_opt = next((r for r in ranked if 9 <= r["hour"] <= 13), ranked[1])
    worst = ranked[-1]

    message = (
        f"For a {day_clean} journey under {weather_proper} weather ({temp_c:.1f} C), "
        f"the quietest daytime travel window is {best['window']} "
        f"(predicted volume: {best['predicted_volume']:,.0f} vehicles/hour; "
        f"historical average: {best['historical_avg']:,.0f} vehicles/hour; "
        f"high-risk probability: {best['proxy_risk_prob'] * 100:.1f}%). "
        f"If you need to travel during business hours, consider {midday_opt['window']} "
        f"(~{midday_opt['predicted_volume']:,.0f} vehicles/hour) and avoid the peak rush around {worst['window']} "
        f"(~{worst['predicted_volume']:,.0f} vehicles/hour)."
    )

    logger.info("Generated travel recommendation for day_type='%s', weather='%s': best=%s", day_clean, weather_proper, best["window"])
    return {
        "day_type": day_clean,
        "weather": weather_proper,
        "best_window": best,
        "business_hour_alternative": midday_opt,
        "peak_window_to_avoid": worst,
        "top_3_windows": ranked[:3],
        "recommendation_text": message,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Smart City Traffic Timing Recommendation System")
    parser.add_argument("--day-type", default="weekday", help="'weekday' or 'weekend'")
    parser.add_argument("--weather", default="Clear", help="Weather condition (e.g., Clear, Clouds, Rain, Snow)")
    parser.add_argument("--temp-c", type=float, default=15.0, help="Expected temperature in Celsius")
    args = parser.parse_args()

    result = recommend_travel_window(day_type=args.day_type, weather=args.weather, temp_c=args.temp_c)
    print("=== Smart City Travel Timing Recommendation ===")
    print(result["recommendation_text"])


if __name__ == "__main__":
    main()
