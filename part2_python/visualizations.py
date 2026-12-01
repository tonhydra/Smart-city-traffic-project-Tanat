"""Visualization module for creating traffic charts with Matplotlib."""

import logging
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def generate_visualizations(df: pd.DataFrame, output_dir: str = "figures") -> list:
    """Create and save three traffic pattern charts to disk.

    Args:
        df: Feature-engineered traffic DataFrame.
        output_dir: Folder path where PNG images are saved.

    Returns:
        List of saved image paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []

    # Chart 1: Average Traffic Demand by Hour
    hourly = df.groupby("hour")["traffic_volume"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    ax.plot(hourly["hour"], hourly["mean"], color="#2B4C7E", marker="o", linewidth=2, label="Average Volume")
    ax.fill_between(
        hourly["hour"],
        (hourly["mean"] - hourly["std"]).clip(lower=0),
        hourly["mean"] + hourly["std"],
        color="#2B4C7E",
        alpha=0.15,
        label="±1 Std. Dev.",
    )
    ax.axvspan(6.5, 8.5, color="#6B8E78", alpha=0.18, label="Morning Peak (07:00–08:00)")
    ax.axvspan(14.5, 17.5, color="#C06C54", alpha=0.18, label="Afternoon Peak (15:00–17:00)")
    ax.set_title("Figure 1: Average Hourly Traffic Volume on Westbound I-94", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Traffic Volume (Vehicles / Hour)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()

    fig1_path = os.path.join(output_dir, "fig1_hourly_demand.png")
    fig.savefig(fig1_path)
    plt.close(fig)
    saved_files.append(fig1_path)
    logger.info("Saved figure to %s", fig1_path)

    # Chart 2: Weekday vs. Weekend Traffic Patterns
    wk = df.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(level=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    ax.plot(wk.index, wk[0], color="#2B4C7E", marker="o", linewidth=2, label="Weekday (Mon–Fri)")
    ax.plot(wk.index, wk[1], color="#C06C54", marker="s", linestyle="--", linewidth=2, label="Weekend (Sat–Sun)")
    ax.set_title("Figure 2: Weekday vs. Weekend Hourly Traffic Volume", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Average Traffic Volume (Vehicles / Hour)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()

    fig2_path = os.path.join(output_dir, "fig2_weekday_vs_weekend.png")
    fig.savefig(fig2_path)
    plt.close(fig)
    saved_files.append(fig2_path)
    logger.info("Saved figure to %s", fig2_path)

    # Chart 3: Average Traffic Volume by Weather Condition
    weather_stats = (
        df.groupby("weather_main")["traffic_volume"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    bars = ax.barh(weather_stats.index, weather_stats["mean"], color="#56728C", height=0.65)
    for bar, (_, row) in zip(bars, weather_stats.iterrows()):
        ax.text(
            bar.get_width() + 45,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean']:,.0f} (n={int(row['count']):,})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 4400)
    ax.set_title("Figure 3: Average Traffic Volume by Weather Condition", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Average Traffic Volume (Vehicles / Hour)")
    ax.set_ylabel("Weather Condition")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    fig3_path = os.path.join(output_dir, "fig3_weather_traffic.png")
    fig.savefig(fig3_path)
    plt.close(fig)
    saved_files.append(fig3_path)
    logger.info("Saved figure to %s", fig3_path)

    return saved_files
