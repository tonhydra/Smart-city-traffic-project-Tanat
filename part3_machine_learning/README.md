# Part 3: Intelligent Mobility Solution (Machine Learning, Deep Learning & MLOps)

## Overview
This folder contains the Part 3 machine learning and AI deliverables for the **Smart City Traffic Intelligence** capstone project on westbound Interstate 94 (I-94). Building on the cleaned and feature-engineered dataset from Parts 1 and 2 (`48,187` hourly records), this solution implements supervised prediction models, unsupervised clustering and association rule mining, a PyTorch LSTM deep learning model with SHAP explainability, MLflow experiment tracking, a travel timing recommendation engine, a FastAPI deployment mock-up, drift monitoring alerts, and a Responsible AI assessment.

## Important Note on Accident Dataset (Documented Proxy Label)
No real accident or collision dataset was provided for this capstone project. Therefore, following the project instructions, a **documented proxy accident-risk label (`high_risk`)** was constructed in `scripts/data_prep.py`:
- First, `traffic_volume` is divided into four quartile categories (`Low`, `Medium`, `High`, `Severe`).
- Second, `high_risk = 1` is assigned only when `High` or `Severe` congestion occurs together with severe or low-visibility weather (`Rain`, `Snow`, `Thunderstorm`, `Squall`, `Fog`, `Mist`, `Haze`, or `Smoke`).
- This proxy label is used strictly to demonstrate the binary classification workflow and must **not** be interpreted as a prediction of actual traffic collisions.

## Folder Structure
```text
capstone_part3/
├── main_part3.py                     # Master runner executing all Part 3 tasks end-to-end
├── scripts/
│   ├── data_prep.py                  # Shared feature preparation and proxy 'high_risk' target creation
│   ├── train_supervised.py           # Task 1: Regression (Linear, RF) & Classification (Logistic, RF)
│   ├── unsupervised_analysis.py      # Task 2: K-Means clustering (k=4) & Apriori association rules
│   ├── dl_and_explainability.py      # Task 3: PyTorch TrafficLSTM (24h window) & SHAP attribution
│   └── mlflow_tracking.py            # Task 4 & 6.2: MLflow experiment tracking & model registry
├── notebooks/
│   └── part3_traffic_ai_workflow.ipynb # Interactive notebook reproducing Part 3 experiments
├── models/                           # Saved model artifacts (.joblib, .pt) & JSON evaluation summaries
├── mlflow/
│   ├── mlruns/                       # MLflow-compatible tracking logs (5 versioned runs)
│   └── model_version_registry.json   # Summary of model versions (v1.0 to v3.0) and metrics
├── recommendation_system/
│   └── recommender.py                # Task 5: Plain-language travel timing recommendation engine
├── deployment/
│   ├── app.py                        # Task 6.3: FastAPI REST endpoint (/health, /predict)
│   ├── simulate_api.py               # Simulates API inference requests
│   └── sample_api_responses.json     # Saved sample JSON inputs and predictions
├── monitoring/
│   ├── drift_monitor.py              # Task 6.4–6.5: Drift detection and PASS / ALERT reporting
│   └── monitoring_report.json        # Saved normal vs. drifted batch audit results
├── figures/                          # Saved evaluation, clustering, SHAP, and monitoring charts
├── part3_pipeline.log                # Complete execution log (INFO and WARNING events)
├── responsible_ai_report.docx        # Task 7: Bias, fairness, governance, and sustainability report
├── final_capstone_report.docx        # Comprehensive capstone report across Parts 1–3
└── README.md                         # Project documentation and usage instructions
```

## Setup & Requirements
- Python 3.10+
- Core libraries: `pandas`, `numpy`, `scikit-learn`, `torch`, `matplotlib`, `joblib`
- Optional API/UI libraries: `fastapi`, `uvicorn`, `mlflow`, `shap`

## How to Run
1. **Run the complete Part 3 pipeline end-to-end:**
   ```bash
   cd capstone_part3
   python main_part3.py
   ```
2. **Run the Travel Timing Recommendation System:**
   ```bash
   python recommendation_system/recommender.py --day-type weekday --weather Clear --temp-c 18.0
   ```
3. **Run the FastAPI Deployment Mock-Up (if `fastapi` and `uvicorn` are installed):**
   ```bash
   uvicorn deployment.app:app --reload
   ```
   Or run the standalone deployment simulation without a web server:
   ```bash
   python deployment/simulate_api.py
   ```
4. **Run Drift Monitoring & Alert Check:**
   ```bash
   python monitoring/drift_monitor.py
   ```

## Logging Configuration
Every script uses `logging.getLogger(__name__)` rather than `print()` for internal progress reporting. Normal milestones (data loading, model training, file saving, normal batch checks) are logged at `INFO` level, while noteworthy events (such as drift alerts in `drift_monitor.py`) are logged at `WARNING` level in `part3_pipeline.log`.
