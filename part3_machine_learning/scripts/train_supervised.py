"""Task 1: Train and evaluate supervised regression and classification models."""

import json
import logging
import os
import sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import FEATURE_COLS, prepare_ml_dataset

logger = logging.getLogger(__name__)


def configure_logging(log_file: str = "part3_pipeline.log") -> None:
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(formatter)
    root.addHandler(ch)
    root.addHandler(fh)


def run_supervised_training(
    data_csv: str | None = None,
    models_dir: str = "models",
    figures_dir: str = "figures",
) -> dict:
    """Train baseline and tree-ensemble models for regression and classification."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = prepare_ml_dataset(source_path=data_csv, save_path=os.path.join("data", "ml_traffic_dataset.csv"))

    X = df[FEATURE_COLS]
    y_reg = df["traffic_volume"]
    y_clf = df["high_risk"]

    # Chronological 80/20 split to prevent temporal leakage
    split_idx = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_clf_train, y_clf_test = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]
    logger.info("Split dataset chronologically: %d train rows, %d test rows", len(X_train), len(X_test))

    # 1. Regression Models (Predict traffic_volume)
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_reg_train)
    pred_lin = lin_reg.predict(X_test)
    mae_lin = float(mean_absolute_error(y_reg_test, pred_lin))
    r2_lin = float(r2_score(y_reg_test, pred_lin))
    logger.info("LinearRegression trained — MAE: %.2f, R2: %.4f", mae_lin, r2_lin)

    rf_reg = RandomForestRegressor(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train, y_reg_train)
    pred_rf = rf_reg.predict(X_test)
    mae_rf = float(mean_absolute_error(y_reg_test, pred_rf))
    r2_rf = float(r2_score(y_reg_test, pred_rf))
    logger.info("RandomForestRegressor trained — MAE: %.2f, R2: %.4f", mae_rf, r2_rf)

    # 2. Classification Models (Predict proxy high_risk)
    log_clf = LogisticRegression(max_iter=1000, random_state=42)
    log_clf.fit(X_train, y_clf_train)
    pred_log = log_clf.predict(X_test)
    prob_log = log_clf.predict_proba(X_test)[:, 1]
    metrics_log = {
        "accuracy": round(float(accuracy_score(y_clf_test, pred_log)), 4),
        "precision": round(float(precision_score(y_clf_test, pred_log)), 4),
        "recall": round(float(recall_score(y_clf_test, pred_log)), 4),
        "f1_score": round(float(f1_score(y_clf_test, pred_log)), 4),
        "roc_auc": round(float(roc_auc_score(y_clf_test, prob_log)), 4),
    }
    logger.info("LogisticRegression trained — Metrics: %s", metrics_log)

    rf_clf = RandomForestClassifier(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1)
    rf_clf.fit(X_train, y_clf_train)
    pred_rfc = rf_clf.predict(X_test)
    prob_rfc = rf_clf.predict_proba(X_test)[:, 1]
    metrics_rfc = {
        "accuracy": round(float(accuracy_score(y_clf_test, pred_rfc)), 4),
        "precision": round(float(precision_score(y_clf_test, pred_rfc)), 4),
        "recall": round(float(recall_score(y_clf_test, pred_rfc)), 4),
        "f1_score": round(float(f1_score(y_clf_test, pred_rfc)), 4),
        "roc_auc": round(float(roc_auc_score(y_clf_test, prob_rfc)), 4),
    }
    logger.info("RandomForestClassifier trained — Metrics: %s", metrics_rfc)

    # Save trained models & metadata
    weather_map = dict(
        df[["weather_main", "weather_main_code"]].drop_duplicates().values
    )
    metadata = {
        "feature_cols": FEATURE_COLS,
        "temp_mean": float(df["temp"].mean()),
        "temp_std": float(df["temp"].std()),
        "q1": float(df["traffic_volume"].quantile(0.25)),
        "q2": float(df["traffic_volume"].quantile(0.50)),
        "q3": float(df["traffic_volume"].quantile(0.75)),
        "weather_map": {str(k): int(v) for k, v in weather_map.items()},
    }
    joblib.dump(lin_reg, os.path.join(models_dir, "linear_regression_v1.joblib"))
    joblib.dump(rf_reg, os.path.join(models_dir, "rf_regressor_v2.joblib"))
    joblib.dump(log_clf, os.path.join(models_dir, "logistic_classifier_v1.joblib"))
    joblib.dump(rf_clf, os.path.join(models_dir, "rf_classifier_v2.joblib"))
    with open(os.path.join(models_dir, "model_metadata.json"), "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)
    logger.info("Saved all 4 supervised models and metadata to '%s/'", models_dir)

    # Compute error breakdown by weather condition for Responsible AI audit
    test_eval = df.iloc[split_idx:].copy()
    test_eval["abs_error_rf"] = np.abs(y_reg_test.values - pred_rf)
    weather_err = (
        test_eval.groupby("weather_main")
        .agg(count=("abs_error_rf", "count"), mae=("abs_error_rf", "mean"))
        .round(2)
        .to_dict(orient="index")
    )

    # Plot Supervised Evaluation Chart (Actual vs Predicted + ROC Curve)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    sample_n = min(150, len(y_reg_test))
    axes[0].plot(range(sample_n), y_reg_test.values[:sample_n], color="#2B4C7E", linewidth=1.6, label="Actual Volume")
    axes[0].plot(range(sample_n), pred_rf[:sample_n], color="#C06C54", linestyle="--", linewidth=1.5, label="RF Predicted")
    axes[0].set_title(f"Regression: RF Volume Forecast (MAE={mae_rf:.1f}, R²={r2_rf:.3f})", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Test Set Sample Hours")
    axes[0].set_ylabel("Traffic Volume (veh/hr)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    fpr1, tpr1, _ = roc_curve(y_clf_test, prob_log)
    fpr2, tpr2, _ = roc_curve(y_clf_test, prob_rfc)
    axes[1].plot(fpr1, tpr1, color="#647687", linestyle="--", linewidth=1.8, label=f"Logistic Regression (AUC={metrics_log['roc_auc']:.3f})")
    axes[1].plot(fpr2, tpr2, color="#2B4C7E", linewidth=2.0, label=f"Random Forest (AUC={metrics_rfc['roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#B0B0B0", linestyle=":")
    axes[1].set_title("Classification: Proxy High-Risk ROC Curve", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    fig_path = os.path.join(figures_dir, "fig1_supervised_evaluation.png")
    fig.savefig(fig_path)
    plt.close(fig)
    logger.info("Saved supervised evaluation figure to '%s'", fig_path)

    results = {
        "regression": {
            "LinearRegression": {"mae": round(mae_lin, 2), "r2": round(r2_lin, 4)},
            "RandomForestRegressor": {"mae": round(mae_rf, 2), "r2": round(r2_rf, 4)},
        },
        "classification": {
            "LogisticRegression": metrics_log,
            "RandomForestClassifier": metrics_rfc,
        },
        "weather_error_audit": weather_err,
    }
    with open(os.path.join(models_dir, "supervised_results.json"), "w", encoding="utf-8") as rf:
        json.dump(results, rf, indent=2)
    return results


if __name__ == "__main__":
    configure_logging()
    run_supervised_training()
