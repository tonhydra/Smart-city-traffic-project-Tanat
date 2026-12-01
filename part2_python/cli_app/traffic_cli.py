"""Command-line application for querying processed traffic data."""

import argparse
from datetime import datetime
import logging
import os
import sys
import pandas as pd

logger = logging.getLogger(__name__)


def configure_cli_logging(log_file: str = "pipeline.log") -> None:
    """Configure logging to save CLI actions to file and show errors on stderr."""
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    err_handler = logging.StreamHandler(sys.stderr)
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(err_handler)


def load_data(data_path: str) -> pd.DataFrame:
    """Load the processed traffic CSV file."""
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Processed data file not found at '{data_path}'. Run pipeline.py first.")
    df = pd.read_csv(data_path, keep_default_na=False)
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df


def cmd_query_datetime(df: pd.DataFrame, dt_text: str) -> None:
    """Show traffic and weather records for a specific date and hour."""
    try:
        target = datetime.strptime(dt_text.strip(), "%Y-%m-%d %H:%M")
    except ValueError as err:
        logger.error("Invalid date/time format '%s': expected 'YYYY-MM-DD HH:MM' (%s)", dt_text, err)
        print(f"Error: Invalid date/time '{dt_text}'. Please use 'YYYY-MM-DD HH:MM' (for example, '2017-05-15 16:00').")
        sys.exit(1)

    rows = df[df["date_time"] == pd.Timestamp(target)]
    if rows.empty:
        logger.warning("No records found for '%s'", target)
        print(f"No traffic data found for {target.strftime('%Y-%m-%d %H:%M')}.")
        return

    print(f"Traffic Details for {target.strftime('%Y-%m-%d %H:%M')}:")
    for _, row in rows.iterrows():
        print(
            f"  Volume: {int(row['traffic_volume']):,} vehicles/hr | "
            f"Congestion: {row['congestion_category']} | "
            f"Weather: {row['weather_main']} ({row['weather_description']}) | "
            f"Temp: {float(row['temp_c']):.1f} C"
        )


def cmd_peak_hours(df: pd.DataFrame, top_n: int) -> None:
    """List the busiest hours of the day by average traffic volume."""
    if top_n < 1 or top_n > 24:
        logger.error("Invalid --top value '%d': must be between 1 and 24", top_n)
        print("Error: --top must be a number between 1 and 24.")
        sys.exit(1)

    summary = (
        df.groupby("hour")
        .agg(
            avg_vol=("traffic_volume", "mean"),
            high_cong_pct=("traffic_volume", lambda s: (s > 5500).mean() * 100),
        )
        .sort_values("avg_vol", ascending=False)
        .head(top_n)
    )

    print(f"Top {top_n} Peak Traffic Hours:")
    for hr, row in summary.iterrows():
        print(
            f"  {int(hr):02d}:00 — Average Volume: {row['avg_vol']:,.1f} vehicles/hr | "
            f"Congestion (>5,500) Rate: {row['high_cong_pct']:.1f}%"
        )


def cmd_compare_weekend(df: pd.DataFrame) -> None:
    """Compare average traffic between weekdays and weekends."""
    stats = df.groupby("is_weekend").agg(
        hours=("traffic_volume", "count"),
        mean_vol=("traffic_volume", "mean"),
        median_vol=("traffic_volume", "median"),
        cong_pct=("traffic_volume", lambda s: (s > 5500).mean() * 100),
    )

    names = {0: "Weekday (Mon-Fri)", 1: "Weekend (Sat-Sun)"}
    print("Weekday vs. Weekend Traffic Summary:")
    for flag, row in stats.iterrows():
        print(
            f"  {names[int(flag)]}: Mean = {row['mean_vol']:,.1f} vehicles/hr | "
            f"Median = {row['median_vol']:,.1f} vehicles/hr | "
            f"Congestion (>5,500) = {row['cong_pct']:.1f}% (n={int(row['hours']):,})"
        )


def cmd_recommend_travel(df: pd.DataFrame, day_type: str, weather: str | None) -> None:
    """Suggest the quietest daytime travel hours (06:00 to 22:00)."""
    dtype = day_type.strip().lower()
    if dtype not in ("weekday", "weekend"):
        logger.error("Invalid --day-type '%s': must be 'weekday' or 'weekend'", day_type)
        print("Error: --day-type must be 'weekday' or 'weekend'.")
        sys.exit(1)

    wk_flag = 1 if dtype == "weekend" else 0
    subset = df[(df["is_weekend"] == wk_flag) & (df["hour"].between(6, 22))]

    if weather:
        valid_map = {w.lower(): w for w in df["weather_main"].unique()}
        w_low = weather.strip().lower()
        if w_low not in valid_map:
            logger.error("Invalid --weather '%s': unknown weather category", weather)
            print(f"Error: Unknown weather '{weather}'. Valid options: {', '.join(sorted(valid_map.values()))}")
            sys.exit(1)
        subset = subset[subset["weather_main"] == valid_map[w_low]]

    best = subset.groupby("hour")["traffic_volume"].mean().sort_values(ascending=True).head(3)
    w_note = f" in {weather.title()} weather" if weather else ""
    print(f"Recommended Daytime Travel Windows ({dtype.capitalize()}{w_note}, 06:00-22:00):")
    for hr, avg_v in best.items():
        print(f"  {int(hr):02d}:00-{int(hr)+1:02d}:00 — Historical Average: {avg_v:,.1f} vehicles/hr")


def main() -> None:
    default_csv = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "processed_traffic.csv"))
    default_log = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "pipeline.log"))

    parser = argparse.ArgumentParser(description="Smart City Traffic CLI Application")
    parser.add_argument("--data", type=str, default=default_csv, help="Path to processed CSV file.")
    parser.add_argument("--log-file", type=str, default=default_log, help="Path to log file.")

    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("query-datetime", help="Check traffic for a specific date and time.")
    p1.add_argument("--datetime", required=True, help="Date and time in 'YYYY-MM-DD HH:MM' format.")

    p2 = sub.add_parser("peak-hours", help="Find the busiest hours of the day.")
    p2.add_argument("--top", type=int, default=5, help="Number of hours to show (default: 5).")

    sub.add_parser("compare-weekend", help="Compare weekday and weekend traffic.")

    p4 = sub.add_parser("recommend-travel", help="Find quiet daytime travel windows.")
    p4.add_argument("--day-type", default="weekday", help="'weekday' or 'weekend' (default: weekday).")
    p4.add_argument("--weather", default=None, help="Optional weather filter (e.g., Clear, Rain).")

    args = parser.parse_args()
    configure_cli_logging(log_file=args.log_file)
    logger.info("CLI command run: '%s' with arguments %s", args.command, vars(args))

    try:
        df = load_data(args.data)
    except (FileNotFoundError, pd.errors.ParserError, OSError) as err:
        logger.error("Could not load processed dataset: %s", err, exc_info=True)
        print(f"Error: {err}")
        sys.exit(1)

    if args.command == "query-datetime":
        cmd_query_datetime(df, args.datetime)
    elif args.command == "peak-hours":
        cmd_peak_hours(df, args.top)
    elif args.command == "compare-weekend":
        cmd_compare_weekend(df)
    elif args.command == "recommend-travel":
        cmd_recommend_travel(df, args.day_type, args.weather)


if __name__ == "__main__":
    main()
