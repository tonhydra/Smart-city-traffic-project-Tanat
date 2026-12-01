"""Main data pipeline script for Smart City Traffic Analytics (Part 2)."""

import argparse
import logging
import os
import sys
import pandas as pd

from feature_engineering import engineer_features
from visualizations import generate_visualizations

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]

DEFAULT_CSV_PATHS = [
    "Metro_Interstate_Traffic_Volume.csv",
    "Metro_Interstate_Traffic_Volume (1).csv",
    os.path.join("..", "Metro_Interstate_Traffic_Volume.csv"),
    os.path.join("..", "Metro_Interstate_Traffic_Volume (1).csv"),
]


def configure_logging(log_file: str = "pipeline.log", debug: bool = False) -> None:
    """Set up console and file logging handlers in the main script."""
    log_level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def find_input_csv(user_path: str | None) -> str:
    """Find the raw CSV file from the given path or default folders."""
    if user_path:
        return user_path
    for path in DEFAULT_CSV_PATHS:
        if os.path.isfile(path):
            return path
    return DEFAULT_CSV_PATHS[0]


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load the raw CSV file using safe file handling."""
    with open(filepath, mode="r", encoding="utf-8") as f:
        df = pd.read_csv(f, keep_default_na=False)
    logger.info(
        "Loaded raw CSV '%s' successfully: %d rows and %d columns",
        filepath,
        df.shape[0],
        df.shape[1],
    )
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Check that all expected columns exist before processing data."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Schema validation failed. Missing columns: {missing}")
    logger.info("Schema validation passed: all %d expected columns found", len(EXPECTED_COLUMNS))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text categories, timestamps, duplicates, and sensor outliers."""
    cleaned = df.copy()

    # Step 1: Standardise text categories
    old_desc = cleaned["weather_description"].copy()
    for col in ("holiday", "weather_main", "weather_description"):
        cleaned[col] = cleaned[col].astype(str).str.strip()
    cleaned["weather_description"] = cleaned["weather_description"].str.lower()

    changed_cat = int((old_desc != cleaned["weather_description"]).sum())
    if changed_cat > 0:
        logger.warning(
            "Modified %d rows in 'weather_description' to standardise lowercase format and spacing",
            changed_cat,
        )
    else:
        logger.info("Categorical text check completed: 0 rows modified")

    # Step 2: Parse and check date_time column
    parsed_dt = pd.to_datetime(cleaned["date_time"], errors="coerce")
    bad_dt = int(parsed_dt.isna().sum())
    if bad_dt > 0:
        cleaned = cleaned.loc[~parsed_dt.isna()].copy()
        cleaned["date_time"] = parsed_dt.loc[~parsed_dt.isna()]
        logger.warning("Dropped %d rows because date_time could not be parsed", bad_dt)
    else:
        cleaned["date_time"] = parsed_dt
        logger.info("Date and time parsing completed: all %d rows are valid", len(cleaned))

    # Step 3: Remove exact duplicate rows
    dup_rows = int(cleaned.duplicated().sum())
    if dup_rows > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        logger.warning("Dropped %d duplicate rows from the dataset", dup_rows)
    else:
        logger.info("Duplicate check completed: 0 duplicate rows found")

    # Step 4: Fix impossible temperature readings (<= 0 K) using monthly medians
    cleaned["_month"] = cleaned["date_time"].dt.month
    monthly_temp_median = {}
    for month in range(1, 13):
        valid_temp = cleaned.loc[(cleaned["_month"] == month) & (cleaned["temp"] > 0), "temp"]
        monthly_temp_median[month] = float(valid_temp.median())
        logger.debug("Month %02d median temperature: %.2f K", month, monthly_temp_median[month])

    temp_fixed = 0
    for idx in cleaned.index:
        if cleaned.at[idx, "temp"] <= 0:
            m = int(cleaned.at[idx, "_month"])
            cleaned.at[idx, "temp"] = monthly_temp_median[m]
            temp_fixed += 1

    if temp_fixed > 0:
        logger.warning(
            "Imputed %d rows in 'temp' using monthly median because temperature was <= 0 K",
            temp_fixed,
        )
    else:
        logger.info("Temperature check completed: 0 invalid values found")

    # Step 5: Fix impossible rainfall readings (< 0 or > 9,000 mm) using monthly medians
    monthly_rain_median = {}
    for month in range(1, 13):
        valid_rain = cleaned.loc[
            (cleaned["_month"] == month) & (cleaned["rain_1h"] >= 0) & (cleaned["rain_1h"] <= 9000),
            "rain_1h",
        ]
        monthly_rain_median[month] = float(valid_rain.median())
        logger.debug("Month %02d median rainfall: %.2f mm", month, monthly_rain_median[month])

    rain_fixed = 0
    for idx in cleaned.index:
        val = cleaned.at[idx, "rain_1h"]
        if val < 0 or val > 9000:
            m = int(cleaned.at[idx, "_month"])
            cleaned.at[idx, "rain_1h"] = monthly_rain_median[m]
            rain_fixed += 1

    if rain_fixed > 0:
        logger.warning(
            "Imputed %d rows in 'rain_1h' using monthly median because rainfall exceeded 9,000 mm",
            rain_fixed,
        )
    else:
        logger.info("Rainfall check completed: 0 invalid values found")

    # Step 6: Check other numeric ranges (clouds_all 0-100, snow_1h >= 0, traffic_volume >= 0)
    out_of_range = int(
        (
            (cleaned["clouds_all"] < 0)
            | (cleaned["clouds_all"] > 100)
            | (cleaned["snow_1h"] < 0)
            | (cleaned["traffic_volume"] < 0)
        ).sum()
    )
    if out_of_range > 0:
        cleaned = cleaned[
            (cleaned["clouds_all"].between(0, 100))
            & (cleaned["snow_1h"] >= 0)
            & (cleaned["traffic_volume"] >= 0)
        ].reset_index(drop=True)
        logger.warning("Dropped %d rows with out-of-range values in clouds, snow, or traffic", out_of_range)
    else:
        logger.info("Range check for clouds_all, snow_1h, and traffic_volume passed: 0 invalid rows")

    cleaned = cleaned.drop(columns=["_month"])
    return cleaned


def run_pipeline(input_csv: str, output_csv: str, figures_dir: str) -> None:
    """Run all pipeline stages from raw data loading to chart generation."""
    logger.info("Starting traffic data pipeline")
    raw_df = load_raw_data(input_csv)
    validate_schema(raw_df)
    cleaned_df = clean_data(raw_df)
    featured_df = engineer_features(cleaned_df)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    featured_df.to_csv(output_csv, index=False)
    logger.info(
        "Saved processed dataset to '%s' (%d rows, %d columns)",
        output_csv,
        featured_df.shape[0],
        featured_df.shape[1],
    )

    generate_visualizations(featured_df, output_dir=figures_dir)
    logger.info("Traffic data pipeline finished successfully")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Smart City Traffic Data Pipeline.")
    parser.add_argument("--input", type=str, default=None, help="Path to raw CSV file.")
    parser.add_argument("--output", type=str, default=os.path.join("data", "processed_traffic.csv"), help="Output CSV path.")
    parser.add_argument("--figures", type=str, default="figures", help="Folder for output figures.")
    parser.add_argument("--log-file", type=str, default="pipeline.log", help="Log file path.")
    parser.add_argument("--debug", action="store_true", help="Show DEBUG log messages.")
    args = parser.parse_args()

    configure_logging(log_file=args.log_file, debug=args.debug)
    csv_path = find_input_csv(args.input)

    try:
        run_pipeline(csv_path, args.output, args.figures)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, KeyError, OSError) as err:
        logger.error("Pipeline failed due to an error: %s", err, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
