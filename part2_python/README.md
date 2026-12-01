# Part 2: Reproducible Traffic Analytics Pipeline (Python)

## Project Overview
This project builds a repeatable Python data pipeline for the **Westbound I-94 Metro Interstate Traffic Volume** dataset. Using the findings from Part 1, the scripts validate the raw CSV file, clean data errors, create machine learning features, save Matplotlib charts, and provide a command-line application for querying traffic patterns.

## Folder Structure
```text
capstone_part2/
├── pipeline.py                 # Main script: loads CSV, checks schema, cleans data, runs pipeline
├── feature_engineering.py      # Creates time, weather, scaled numerical, and congestion features
├── visualizations.py           # Saves 3 Matplotlib charts to the figures/ folder
├── cli_app/
│   └── traffic_cli.py          # Command-line tool with 4 query commands
├── figures/
│   ├── fig1_hourly_demand.png
│   ├── fig2_weekday_vs_weekend.png
│   └── fig3_weather_traffic.png
├── data/
│   └── processed_traffic.csv   # Cleaned and feature-engineered data (48,187 rows x 24 columns)
├── pipeline.log                # Sample log file showing INFO, WARNING, and ERROR records
├── part2_report.docx           # 2-page written summary of methods and findings
└── README.md                   # Instructions and logging documentation
```

## Requirements
- Python 3.10 or later
- Libraries: `pandas`, `numpy`, `matplotlib`

Install required packages:
```bash
pip install pandas numpy matplotlib
```

## How to Run the Pipeline
Place `Metro_Interstate_Traffic_Volume.csv` in the `capstone_part2/` folder (or parent folder) and run:

1. **Normal Run (INFO logging):**
   ```bash
   python pipeline.py
   ```
2. **Debug Run (shows monthly medians, scaling values, and quartiles):**
   ```bash
   python pipeline.py --input path/to/Metro_Interstate_Traffic_Volume.csv --debug
   ```

## How to Run the CLI Application
After running `pipeline.py`, use `cli_app/traffic_cli.py` to query the processed data:

1. **Check traffic for a specific date and time:**
   ```bash
   python cli_app/traffic_cli.py query-datetime --datetime "2017-05-15 16:00"
   ```
2. **View the top 5 busiest hours:**
   ```bash
   python cli_app/traffic_cli.py peak-hours --top 5
   ```
3. **Compare weekday and weekend traffic:**
   ```bash
   python cli_app/traffic_cli.py compare-weekend
   ```
4. **Get recommended daytime travel hours (06:00–22:00):**
   ```bash
   python cli_app/traffic_cli.py recommend-travel --day-type weekday --weather Clear
   ```

## Logging Setup and Levels
- **Logger Creation:** Every Python file creates its own logger using `logging.getLogger(__name__)`.
- **Log Handlers:** Console and file handlers are set up only in the main scripts (`pipeline.py` and `traffic_cli.py`). All logs are written to `pipeline.log`.
- **Log Format:** `%(asctime)s - %(levelname)s - %(name)s - %(message)s`
- **Log Levels Used:**
  - `DEBUG`: Detailed calculation values (monthly medians, scaling statistics, and quartile thresholds). Only shown when `--debug` is used.
  - `INFO`: Normal steps (CSV loaded with row/column counts, schema check passed, dataset shape before and after feature engineering, saved figure paths, and CLI commands run).
  - `WARNING`: Data cleaning changes (1,730 rows standardized in `weather_description`, 17 duplicate rows removed, 10 `0 K` temperatures imputed, and 1 `9,831.3 mm` rainfall outlier imputed).
  - `ERROR`: File errors, schema errors, or wrong user date inputs in the CLI app, handled cleanly without crashing.

## Feature Engineering and Congestion Logic
- **Time Features:** `hour` (0–23), `day_of_week` (0–6), `is_weekend` (1 for Sat–Sun, 0 for Mon–Fri), and cyclical sine/cosine features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`).
- **Weather Features:** `is_holiday`, `is_clear_weather`, `is_severe_weather`, and numeric category `weather_main_code`.
- **Scaled Features:** `temp_scaled` (standardised Kelvin temperature) and `clouds_norm` (Min-Max normalised cloud cover between 0 and 1).
- **Congestion Category (`congestion_category`):** Divided into four groups using quartiles of `traffic_volume`: `Low` (<= 1,194), `Medium` (1,195–3,380), `High` (3,381–4,933), and `Severe` (> 4,933).
