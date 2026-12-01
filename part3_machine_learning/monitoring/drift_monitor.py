"""Task 6.4 & 6.5: Model drift monitoring and PASS / ALERT reporting."""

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
from sklearn.metrics import mean_absolute_error

logger = logging.getLogger(__name__)


def evaluate_batch_drift(
    batch_name: str,
    batch_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    rf_reg,
    feature_cols: list,
    baseline_mae: float,
) -> dict:
    """Check prediction error drift and feature distribution drift for an incoming batch."""
    preds = rf_reg.predict(batch_df[feature_cols])
    batch_mae = float(mean_absolute_error(batch_df["traffic_volume"], preds))
    mae_ratio = batch_mae / baseline_mae

    # Feature distribution drift (z-shift in temperature and severe weather rate shift)
    ref_temp_mean = float(ref_df["temp_scaled"].mean())
    ref_temp_std = float(ref_df["temp_scaled"].std())
    batch_temp_mean = float(batch_df["temp_scaled"].mean())
    temp_shift_sigma = abs(batch_temp_mean - ref_temp_mean) / max(ref_temp_std, 1e-6)

    ref_sev_rate = float(ref_df["is_severe_weather"].mean())
    batch_sev_rate = float(batch_df["is_severe_weather"].mean())
    sev_rate_diff = abs(batch_sev_rate - ref_sev_rate)

    # Alert thresholds: MAE increases > 25% OR temp shifts > 0.75 SD OR severe weather share shifts > 20%
    alert_reasons = []
    if mae_ratio > 1.25:
        alert_reasons.append(f"Prediction MAE degraded by {(mae_ratio - 1)*100:.1f}% ({batch_mae:.1f} vs baseline {baseline_mae:.1f})")
    if temp_shift_sigma > 0.75:
        alert_reasons.append(f"Temperature distribution shifted by {temp_shift_sigma:.2f} SD")
    if sev_rate_diff > 0.20:
        alert_reasons.append(f"Severe weather share shifted by {sev_rate_diff*100:.1f} percentage points")

    if alert_reasons:
        status = "ALERT / Requires investigation"
        logger.warning(
            "Monitoring alert triggered for '%s': %s | Reasons: %s",
            batch_name,
            status,
            "; ".join(alert_reasons),
        )
    else:
        status = "PASS / Normal"
        logger.info(
            "Monitoring check passed for '%s': %s (MAE=%.2f, TempShift=%.2f SD)",
            batch_name,
            status,
            batch_mae,
            temp_shift_sigma,
        )

    return {
        "batch_name": batch_name,
        "status": status,
        "baseline_mae": round(baseline_mae, 2),
        "batch_mae": round(batch_mae, 2),
        "mae_ratio": round(mae_ratio, 3),
        "temp_shift_sigma": round(temp_shift_sigma, 3),
        "severe_weather_rate_diff": round(sev_rate_diff, 3),
        "alert_reasons": alert_reasons,
    }


def run_monitoring_simulation(
    data_csv: str | None = None,
    models_dir: str | None = None,
    figures_dir: str | None = None,
) -> list:
    """Simulate normal vs. drifted production batches and generate a monitoring dashboard report."""
    base_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = data_csv or os.path.join(base_root, "data", "ml_traffic_dataset.csv")
    m_dir = models_dir or os.path.join(base_root, "models")
    f_dir = figures_dir or os.path.join(base_root, "figures")
    os.makedirs(f_dir, exist_ok=True)

    df = pd.read_csv(csv_path, keep_default_na=False)
    rf_reg = joblib.load(os.path.join(m_dir, "rf_regressor_v2.joblib"))
    with open(os.path.join(m_dir, "model_metadata.json"), "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    with open(os.path.join(m_dir, "supervised_results.json"), "r", encoding="utf-8") as sf:
        sup = json.load(sf)

    feature_cols = meta["feature_cols"]
    baseline_mae = float(sup["regression"]["RandomForestRegressor"]["mae"])

    split_idx = int(len(df) * 0.80)
    ref_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:].copy()

    # Batch 1: Normal recent production slice
    normal_batch = test_df.iloc[-500:].copy()

    # Batch 2: Simulated anomalous winter storm + sensor temperature drift + special event surge
    drifted_batch = test_df.iloc[-500:].copy()
    drifted_batch["temp_scaled"] = drifted_batch["temp_scaled"] - 1.8
    drifted_batch["is_severe_weather"] = 1
    drifted_batch["traffic_volume"] = (drifted_batch["traffic_volume"] * 0.72).astype(int)

    rep_normal = evaluate_batch_drift("Production_Batch_01_Normal", normal_batch, ref_df, rf_reg, feature_cols, baseline_mae)
    rep_drifted = evaluate_batch_drift("Production_Batch_02_WinterDrift", drifted_batch, ref_df, rf_reg, feature_cols, baseline_mae)

    reports = [rep_normal, rep_drifted]
    out_json = os.path.join(os.path.dirname(__file__), "monitoring_report.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(reports, jf, indent=2)
    logger.info("Saved drift monitoring report to '%s'", out_json)

    # Create visual monitoring status chart
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=150)
    names = ["Baseline Test", "Batch 01 (Normal)", "Batch 02 (Drifted)"]
    maes = [baseline_mae, rep_normal["batch_mae"], rep_drifted["batch_mae"]]
    colors = ["#56728C", "#6B8E78", "#C06C54"]
    bars = ax.bar(names, maes, color=colors, width=0.48)
    threshold_mae = baseline_mae * 1.25
    ax.axhline(threshold_mae, color="#B86B52", linestyle="--", linewidth=1.4, label=f"Alert Threshold (+25% MAE = {threshold_mae:.1f})")
    for bar, val in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 15, f"{val:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(maes) * 1.22)
    ax.set_title("MLOps Model Drift Monitoring: Prediction MAE vs. Alert Threshold", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Absolute Error (Vehicles / Hour)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.5)
    plt.tight_layout()

    mon_fig = os.path.join(f_dir, "fig4_monitoring_drift.png")
    fig.savefig(mon_fig)
    plt.close(fig)
    logger.info("Saved monitoring drift chart to '%s'", mon_fig)

    return reports


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    reps = run_monitoring_simulation()
    for r in reps:
        print(f"[{r['batch_name']}] Status: {r['status']} | MAE: {r['batch_mae']} (Baseline: {r['baseline_mae']})")
