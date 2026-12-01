"""Shared data preparation and proxy accident-risk label creation for Part 3."""

import logging
import os
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = {"Rain", "Snow", "Thunderstorm", "Squall", "Fog", "Mist"}
LOW_VISIBILITY_WEATHER = {"Fog", "Mist", "Haze", "Smoke"}

FEATURE_COLS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_holiday",
    "temp_scaled",
    "clouds_norm",
    "rain_1h",
    "snow_1h",
    "weather_main_code",
    "is_severe_weather",
    "is_low_visibility",
]

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ml_traffic_dataset.csv"),
    os.path.join("..", "capstone_part2", "data", "processed_traffic.csv"),
    os.path.join("..", "Metro_Interstate_Traffic_Volume (1).csv"),
    os.path.join("..", "Metro_Interstate_Traffic_Volume.csv"),
]


def prepare_ml_dataset(source_path: str | None = None, save_path: str | None = None) -> pd.DataFrame:
    """Load cleaned traffic data and create quartile congestion and proxy high_risk labels."""
    chosen_path = source_path
    if not chosen_path:
        for cand in DEFAULT_DATA_CANDIDATES:
            if os.path.isfile(cand):
                chosen_path = cand
                break

    if not chosen_path or not os.path.isfile(chosen_path):
        raise FileNotFoundError("Could not find processed or raw traffic dataset CSV.")

    df = pd.read_csv(chosen_path, keep_default_na=False)
    logger.info("Loaded dataset from '%s': %d rows, %d columns", chosen_path, df.shape[0], df.shape[1])

    # If raw CSV was loaded directly, apply basic cleaning & feature engineering
    if "hour_sin" not in df.columns:
        orig_len = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        dropped = orig_len - len(df)
        if dropped > 0:
            logger.warning("Dropped %d duplicate rows during raw data preparation", dropped)

        df["date_time"] = pd.to_datetime(df["date_time"])
        df["_month"] = df["date_time"].dt.month
        for m in range(1, 13):
            med_t = float(df.loc[(df["_month"] == m) & (df["temp"] > 0), "temp"].median())
            df.loc[(df["_month"] == m) & (df["temp"] <= 0), "temp"] = med_t
            med_r = float(df.loc[(df["_month"] == m) & (df["rain_1h"] <= 9000), "rain_1h"].median())
            df.loc[(df["_month"] == m) & (df["rain_1h"] > 9000), "rain_1h"] = med_r
        df = df.drop(columns=["_month"])

        df["hour"] = df["date_time"].dt.hour
        df["day_of_week"] = df["date_time"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
        df["is_holiday"] = (df["holiday"] != "None").astype(int)
        df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
        cats = sorted(df["weather_main"].unique())
        df["weather_main_code"] = df["weather_main"].map({c: i for i, c in enumerate(cats)})
        df["temp_c"] = df["temp"] - 273.15
        df["temp_scaled"] = (df["temp"] - df["temp"].mean()) / df["temp"].std()
        df["clouds_norm"] = df["clouds_all"] / 100.0

    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)

    # Low visibility indicator
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)

    # Congestion category (data-driven quartiles of traffic_volume)
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.50, 0.75]).values

    def bucket(v: float) -> str:
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)

    # Proxy accident-risk label (demonstration only — not real accident records)
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)

    logger.info(
        "Created proxy 'high_risk' label: %d positive cases (%.2f%% of dataset)",
        int(df["high_risk"].sum()),
        df["high_risk"].mean() * 100.0,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info("Saved prepared ML dataset to '%s'", save_path)

    return df
