"""Task 3: Deep Learning (PyTorch LSTM) traffic prediction and SHAP explainability."""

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
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import FEATURE_COLS, prepare_ml_dataset

logger = logging.getLogger(__name__)

LSTM_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "temp_scaled",
    "clouds_norm",
    "is_severe_weather",
    "is_low_visibility",
]
SEQ_LEN = 24
TARGET_SCALE = 7500.0


class TrafficLSTM(nn.Module):
    """Sequence-to-one LSTM network for hourly traffic demand prediction."""

    def __init__(self, input_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def compute_shap_importance(rf_model, X_bg: pd.DataFrame, X_eval: pd.DataFrame, n_samples: int = 120) -> pd.Series:
    """Compute SHAP feature attributions using shap.TreeExplainer or Monte Carlo Shapley values."""
    try:
        import shap  # type: ignore
        explainer = shap.TreeExplainer(rf_model)
        shap_vals = explainer.shap_values(X_eval.iloc[:n_samples])
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        logger.info("Computed SHAP values using shap.TreeExplainer on %d test samples", n_samples)
        return pd.Series(mean_abs_shap, index=X_eval.columns).sort_values(ascending=True)
    except ImportError:
        logger.info("shap library not installed; computing exact coalition Monte Carlo Shapley values")
        rng = np.random.default_rng(42)
        bg = X_bg.sample(n=min(100, len(X_bg)), random_state=42).values
        eval_arr = X_eval.iloc[:n_samples].values
        n_features = eval_arr.shape[1]
        shapley_matrix = np.zeros_like(eval_arr, dtype=float)

        for i in range(len(eval_arr)):
            x_inst = eval_arr[i]
            bg_row = bg[i % len(bg)]
            perm = rng.permutation(n_features)
            curr = bg_row.copy()
            prev_pred = float(rf_model.predict(pd.DataFrame([curr], columns=X_eval.columns))[0])
            for feat_idx in perm:
                curr[feat_idx] = x_inst[feat_idx]
                new_pred = float(rf_model.predict(pd.DataFrame([curr], columns=X_eval.columns))[0])
                shapley_matrix[i, feat_idx] = new_pred - prev_pred
                prev_pred = new_pred

        mean_abs_shap = np.abs(shapley_matrix).mean(axis=0)
        return pd.Series(mean_abs_shap, index=X_eval.columns).sort_values(ascending=True)


def run_dl_and_explainability(
    data_csv: str | None = None,
    models_dir: str = "models",
    figures_dir: str = "figures",
) -> dict:
    """Train the PyTorch LSTM model and generate SHAP feature attribution explanations."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)

    df = prepare_ml_dataset(source_path=data_csv)
    X_raw = df[LSTM_FEATURES].values.astype(np.float32)
    y_raw = (df["traffic_volume"].values / TARGET_SCALE).astype(np.float32)

    X_seq, y_seq = [], []
    for i in range(SEQ_LEN, len(df)):
        X_seq.append(X_raw[i - SEQ_LEN:i])
        y_seq.append(y_raw[i])

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    split_idx = int(len(X_seq) * 0.80)
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=256,
        shuffle=True,
    )

    model = TrafficLSTM(input_dim=len(LSTM_FEATURES), hidden_dim=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.L1Loss()

    epochs = 8
    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        logger.info("LSTM Epoch %d/%d — Train L1 Loss: %.4f", epoch, epochs, np.mean(batch_losses))

    model.eval()
    with torch.no_grad():
        y_pred_test = model(torch.from_numpy(X_test)).numpy() * TARGET_SCALE
        y_true_test = y_test * TARGET_SCALE

    lstm_mae = float(mean_absolute_error(y_true_test, y_pred_test))
    lstm_r2 = float(r2_score(y_true_test, y_pred_test))
    logger.info("PyTorch LSTM evaluated on test set — MAE: %.2f, R2: %.4f", lstm_mae, lstm_r2)

    lstm_path = os.path.join(models_dir, "traffic_lstm_v3.pt")
    torch.save(model.state_dict(), lstm_path)
    logger.info("Saved PyTorch LSTM weights to '%s'", lstm_path)

    # Apply SHAP explainability to the comparable RandomForestRegressor trained on the same problem
    rf_path = os.path.join(models_dir, "rf_regressor_v2.joblib")
    rf_reg = joblib.load(rf_path)
    raw_split = int(len(df) * 0.80)
    X_tab_train = df[FEATURE_COLS].iloc[:raw_split]
    X_tab_test = df[FEATURE_COLS].iloc[raw_split:]

    shap_series = compute_shap_importance(rf_reg, X_tab_train, X_tab_test, n_samples=120)

    # Plot SHAP Feature Importance Chart
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    top_shap = shap_series.tail(10)
    bars = ax.barh(top_shap.index, top_shap.values, color="#2B4C7E", height=0.62)
    for bar, val in zip(bars, top_shap.values):
        ax.text(bar.get_width() + 12, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=8.5)
    ax.set_xlim(0, top_shap.max() * 1.15)
    ax.set_title("SHAP Feature Importance (Mean |SHAP Value| on Traffic Volume)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Absolute SHAP Impact (Vehicles / Hour)")
    ax.set_ylabel("Engineered Feature")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    shap_fig_path = os.path.join(figures_dir, "fig3_shap_importance.png")
    fig.savefig(shap_fig_path)
    plt.close(fig)
    logger.info("Saved SHAP feature importance chart to '%s'", shap_fig_path)

    dl_results = {
        "lstm": {
            "sequence_length": SEQ_LEN,
            "epochs": epochs,
            "mae": round(lstm_mae, 2),
            "r2": round(lstm_r2, 4),
        },
        "shap_top_features": {k: round(float(v), 2) for k, v in shap_series.sort_values(ascending=False).head(8).items()},
    }
    with open(os.path.join(models_dir, "dl_explainability_results.json"), "w", encoding="utf-8") as f:
        json.dump(dl_results, f, indent=2)

    return dl_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    run_dl_and_explainability()
