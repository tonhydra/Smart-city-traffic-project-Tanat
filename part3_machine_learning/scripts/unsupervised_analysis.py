"""Task 2: Unsupervised traffic clustering (K-Means) and Association Rule Mining."""

from itertools import combinations
import json
import logging
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import prepare_ml_dataset

logger = logging.getLogger(__name__)


def run_unsupervised_analysis(
    data_csv: str | None = None,
    models_dir: str = "models",
    figures_dir: str = "figures",
) -> dict:
    """Perform K-Means traffic condition clustering and Apriori association rule mining."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = prepare_ml_dataset(source_path=data_csv)

    # 1. K-Means Clustering (k=4) on traffic and weather conditions
    cluster_features = ["hour_sin", "hour_cos", "is_weekend", "is_severe_weather", "temp_scaled", "traffic_volume"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_features])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)
    logger.info("Completed K-Means clustering (k=4) across %d traffic observations", len(df))

    cluster_profiles = (
        df.groupby("cluster")
        .agg(
            count=("traffic_volume", "count"),
            avg_volume=("traffic_volume", "mean"),
            avg_hour=("hour", "mean"),
            weekend_pct=("is_weekend", lambda s: s.mean() * 100.0),
            severe_weather_pct=("is_severe_weather", lambda s: s.mean() * 100.0),
            avg_temp_c=("temp_c", "mean"),
            high_risk_pct=("high_risk", lambda s: s.mean() * 100.0),
        )
        .round(2)
    )

    # Plot K-Means Clusters (Hour vs Traffic Volume)
    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=150)
    palette = ["#56728C", "#8EA895", "#C06C54", "#2B4C7E"]
    labels = [
        "Cluster 0: Weekend Daytime Travel",
        "Cluster 1: Off-Peak / Nighttime Low Flow",
        "Cluster 2: Morning & Adverse-Weather Commute",
        "Cluster 3: Warm Afternoon Rush Peak",
    ]
    sample_df = df.sample(n=min(4000, len(df)), random_state=42)
    for cid in range(4):
        sub = sample_df[sample_df["cluster"] == cid]
        ax.scatter(sub["hour"], sub["traffic_volume"], s=10, alpha=0.45, color=palette[cid], label=labels[cid])

    ax.set_title("K-Means Traffic Condition Clusters (Hour vs. Traffic Volume)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Traffic Volume (Vehicles / Hour)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="upper left", markerscale=2.2)
    plt.tight_layout()

    km_fig_path = os.path.join(figures_dir, "fig2_kmeans_clusters.png")
    fig.savefig(km_fig_path)
    plt.close(fig)
    logger.info("Saved K-Means clustering chart to '%s'", km_fig_path)

    # 2. Association Rule Mining (Apriori on discretised time, day type, weather, and congestion)
    def discretise_hour(h: int) -> str:
        if 0 <= h <= 5:
            return "Time=Night(00-05)"
        elif 6 <= h <= 9:
            return "Time=MorningRush(06-09)"
        elif 10 <= h <= 14:
            return "Time=Midday(10-14)"
        elif 15 <= h <= 18:
            return "Time=AfternoonRush(15-18)"
        return "Time=Evening(19-23)"

    def discretise_weather(w: str) -> str:
        if w == "Clear":
            return "Weather=Clear"
        elif w == "Clouds":
            return "Weather=Clouds"
        return "Weather=Adverse"

    tx = pd.DataFrame({
        "time": df["hour"].apply(discretise_hour),
        "day": df["is_weekend"].map({0: "Day=Weekday", 1: "Day=Weekend"}),
        "weather": df["weather_main"].apply(discretise_weather),
        "congestion": "Congestion=" + df["congestion_category"],
    })

    ohe = pd.get_dummies(tx, prefix="", prefix_sep="")
    item_supports = ohe.mean().to_dict()
    antecedent_items = [c for c in ohe.columns if not c.startswith("Congestion=")]
    consequent_items = [c for c in ohe.columns if c.startswith("Congestion=")]

    min_support = 0.03
    min_confidence = 0.50
    rules = []
    for k in (1, 2, 3):
        for ant in combinations(antecedent_items, k):
            prefixes = [item.split("=")[0] for item in ant]
            if len(prefixes) != len(set(prefixes)):
                continue
            ant_mask = ohe[list(ant)].all(axis=1)
            supp_ant = float(ant_mask.mean())
            if supp_ant < min_support:
                continue
            for tgt in consequent_items:
                supp_both = float((ant_mask & ohe[tgt]).mean())
                if supp_both < min_support:
                    continue
                conf = supp_both / supp_ant
                if conf >= min_confidence:
                    lift = conf / float(item_supports[tgt])
                    rules.append({
                        "antecedents": " AND ".join(ant),
                        "consequent": tgt,
                        "support": round(supp_both, 4),
                        "confidence": round(conf, 4),
                        "lift": round(lift, 4),
                    })

    rules_df = pd.DataFrame(rules).sort_values("lift", ascending=False).reset_index(drop=True)
    logger.info("Mined %d association rules (min_support=%.2f, min_confidence=%.2f)", len(rules_df), min_support, min_confidence)

    output = {
        "kmeans_clusters": cluster_profiles.to_dict(orient="index"),
        "top_rules_overall": rules_df.head(6).to_dict(orient="records"),
        "top_severe_rules": rules_df[rules_df["consequent"] == "Congestion=Severe"].head(3).to_dict(orient="records"),
    }
    with open(os.path.join(models_dir, "unsupervised_results.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    run_unsupervised_analysis()
