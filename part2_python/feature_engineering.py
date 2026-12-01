"""Feature engineering module for the traffic analytics pipeline."""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = {"Rain", "Snow", "Thunderstorm", "Squall", "Fog", "Mist"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time, weather, scaled numerical, and congestion features for ML.

    Args:
        df: Cleaned traffic DataFrame with a valid 'date_time' column.

    Returns:
        DataFrame with new engineered features added.
    """
    logger.info(
        "Dataset shape before feature engineering: %d rows, %d columns",
        df.shape[0],
        df.shape[1],
    )

    featured = df.copy()

    # 1. Time features
    dt = pd.to_datetime(featured["date_time"])
    featured["hour"] = dt.dt.hour
    featured["day_of_week"] = dt.dt.dayofweek
    featured["is_weekend"] = (featured["day_of_week"] >= 5).astype(int)

    # Cyclical encoding for hour (0-23) and day of week (0-6)
    featured["hour_sin"] = np.sin(2 * np.pi * featured["hour"] / 24.0)
    featured["hour_cos"] = np.cos(2 * np.pi * featured["hour"] / 24.0)
    featured["dow_sin"] = np.sin(2 * np.pi * featured["day_of_week"] / 7.0)
    featured["dow_cos"] = np.cos(2 * np.pi * featured["day_of_week"] / 7.0)
    logger.debug("Added time features: hour, day_of_week, is_weekend, and sin/cos encodings")

    # 2. Weather and holiday features
    featured["is_holiday"] = (featured["holiday"] != "None").astype(int)
    featured["is_clear_weather"] = (featured["weather_main"] == "Clear").astype(int)
    featured["is_severe_weather"] = featured["weather_main"].isin(SEVERE_WEATHER).astype(int)

    weather_categories = sorted(featured["weather_main"].unique())
    weather_map = {name: idx for idx, name in enumerate(weather_categories)}
    featured["weather_main_code"] = featured["weather_main"].map(weather_map)
    logger.debug("Weather category mapping: %s", weather_map)

    # 3. Scaled numerical features (Standard scaling for temp, Min-Max scaling for clouds_all)
    featured["temp_c"] = featured["temp"] - 273.15
    temp_mean = float(featured["temp"].mean())
    temp_std = float(featured["temp"].std())
    featured["temp_scaled"] = (featured["temp"] - temp_mean) / temp_std

    clouds_min = float(featured["clouds_all"].min())
    clouds_max = float(featured["clouds_all"].max())
    featured["clouds_norm"] = (featured["clouds_all"] - clouds_min) / (clouds_max - clouds_min)
    logger.debug(
        "Scaling values — temp mean=%.2f, std=%.2f | clouds_all min=%.1f, max=%.1f",
        temp_mean,
        temp_std,
        clouds_min,
        clouds_max,
    )

    # 4. Data-driven congestion category based on traffic_volume quartiles
    q1, q2, q3 = featured["traffic_volume"].quantile([0.25, 0.50, 0.75]).values
    logger.debug(
        "Traffic volume quartile thresholds — Q1=%.2f, Q2=%.2f, Q3=%.2f",
        q1,
        q2,
        q3,
    )

    def get_congestion_level(volume: float) -> str:
        if volume <= q1:
            return "Low"
        if volume <= q2:
            return "Medium"
        if volume <= q3:
            return "High"
        return "Severe"

    featured["congestion_category"] = featured["traffic_volume"].apply(get_congestion_level)

    logger.info(
        "Dataset shape after feature engineering: %d rows, %d columns",
        featured.shape[0],
        featured.shape[1],
    )
    return featured
