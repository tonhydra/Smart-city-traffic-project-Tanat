# Smart City Traffic Intelligence Capstone Project

## Overview
This repository presents an end-to-end data analytics, data engineering, and machine learning solution for the **Westbound I-94 Metro Interstate Traffic Volume** dataset (Minneapolis–St. Paul).

## Repository Structure
- `part1_data_analytics/` — SQLite traffic queries, descriptive statistics & probability analysis (Excel), Power BI dashboard, and insights report.
- `part2_python/` — Reproducible Python data pipeline with schema validation, cleaning, feature engineering, Matplotlib visualizations, CLI analytics app, and `pipeline.log`.
- `part3_machine_learning/` — Supervised models (Regression & Classification using a documented proxy `high_risk` label), K-Means clustering, association rule mining, PyTorch LSTM with SHAP explainability, MLflow tracking logs, travel timing recommender, FastAPI mock-up, drift monitoring, and Responsible AI report.
- `final_capstone_report.pdf` — Summary report covering methodology and findings across Parts 1 to 3.

## Note on Accident Dataset
No real accident dataset was provided for this project. In Part 3, a documented proxy label (`high_risk`) is created when High/Severe traffic congestion occurs together with severe or low-visibility weather conditions strictly to demonstrate the classification workflow.
