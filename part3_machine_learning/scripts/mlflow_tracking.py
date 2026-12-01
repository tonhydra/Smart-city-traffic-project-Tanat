"""Task 4 & Task 6.1-6.2: Experiment tracking and model versioning with MLflow."""

import json
import logging
import os
import time
import uuid

logger = logging.getLogger(__name__)


def log_experiments_to_mlflow(
    sup_results: dict,
    dl_results: dict,
    mlruns_dir: str = os.path.join("mlflow", "mlruns"),
) -> dict:
    """Log model versions, parameters, and metrics using MLflow (with local mlruns fallback)."""
    os.makedirs(mlruns_dir, exist_ok=True)

    runs_spec = [
        {
            "run_name": "v1.0-linear-regression-baseline",
            "model_version": "v1.0",
            "task": "regression",
            "params": {"algorithm": "LinearRegression", "features": "15_engineered", "split": "80_20_chronological"},
            "metrics": sup_results["regression"]["LinearRegression"],
        },
        {
            "run_name": "v2.0-random-forest-regressor",
            "model_version": "v2.0",
            "task": "regression",
            "params": {"algorithm": "RandomForestRegressor", "n_estimators": "120", "max_depth": "14"},
            "metrics": sup_results["regression"]["RandomForestRegressor"],
        },
        {
            "run_name": "v3.0-pytorch-lstm-forecaster",
            "model_version": "v3.0",
            "task": "deep_learning_regression",
            "params": {
                "algorithm": "TrafficLSTM",
                "sequence_length": str(dl_results["lstm"]["sequence_length"]),
                "epochs": str(dl_results["lstm"]["epochs"]),
            },
            "metrics": {"mae": dl_results["lstm"]["mae"], "r2": dl_results["lstm"]["r2"]},
        },
        {
            "run_name": "v1.0-logistic-risk-classifier",
            "model_version": "v1.0",
            "task": "classification_proxy_risk",
            "params": {"algorithm": "LogisticRegression", "max_iter": "1000", "target": "proxy_high_risk"},
            "metrics": sup_results["classification"]["LogisticRegression"],
        },
        {
            "run_name": "v2.0-rf-risk-classifier",
            "model_version": "v2.0",
            "task": "classification_proxy_risk",
            "params": {"algorithm": "RandomForestClassifier", "n_estimators": "120", "max_depth": "14"},
            "metrics": sup_results["classification"]["RandomForestClassifier"],
        },
    ]

    try:
        import mlflow  # type: ignore

        mlflow.set_tracking_uri(f"file:{os.path.abspath(mlruns_dir)}")
        mlflow.set_experiment("Smart_City_Traffic_Intelligence")
        for spec in runs_spec:
            with mlflow.start_run(run_name=spec["run_name"]):
                mlflow.set_tag("model_version", spec["model_version"])
                mlflow.set_tag("task_type", spec["task"])
                mlflow.log_params(spec["params"])
                mlflow.log_metrics(spec["metrics"])
        logger.info("Logged %d versioned runs using official MLflow package to '%s'", len(runs_spec), mlruns_dir)

    except (ImportError, AttributeError):
        # Create genuine MLflow file-store directory structure so 'mlflow ui' works out of the box
        exp_id = "1"
        exp_dir = os.path.join(mlruns_dir, exp_id)
        os.makedirs(exp_dir, exist_ok=True)
        now_ms = int(time.time() * 1000)

        with open(os.path.join(exp_dir, "meta.yaml"), "w", encoding="utf-8") as ef:
            ef.write(
                f"artifact_location: file://{os.path.abspath(exp_dir)}\n"
                f"creation_time: {now_ms}\n"
                f"experiment_id: '{exp_id}'\n"
                f"last_update_time: {now_ms}\n"
                f"lifecycle_stage: active\n"
                f"name: Smart_City_Traffic_Intelligence\n"
            )

        for spec in runs_spec:
            run_id = uuid.uuid4().hex
            run_dir = os.path.join(exp_dir, run_id)
            for sub in ("params", "metrics", "tags", "artifacts"):
                os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

            with open(os.path.join(run_dir, "meta.yaml"), "w", encoding="utf-8") as rf:
                rf.write(
                    f"artifact_uri: file://{os.path.abspath(os.path.join(run_dir, 'artifacts'))}\n"
                    f"end_time: {now_ms + 500}\n"
                    f"entry_point_name: ''\n"
                    f"experiment_id: '{exp_id}'\n"
                    f"lifecycle_stage: active\n"
                    f"run_id: {run_id}\n"
                    f"run_name: {spec['run_name']}\n"
                    f"source_name: ''\n"
                    f"source_type: 4\n"
                    f"source_version: ''\n"
                    f"start_time: {now_ms}\n"
                    f"status: 3\n"
                    f"user_id: smart_city_team\n"
                )

            for pk, pv in spec["params"].items():
                with open(os.path.join(run_dir, "params", pk), "w", encoding="utf-8") as pf:
                    pf.write(str(pv))

            for mk, mv in spec["metrics"].items():
                with open(os.path.join(run_dir, "metrics", mk), "w", encoding="utf-8") as mf:
                    mf.write(f"{now_ms} {mv} 0\n")

            with open(os.path.join(run_dir, "tags", "mlflow.runName"), "w", encoding="utf-8") as tf:
                tf.write(spec["run_name"])
            with open(os.path.join(run_dir, "tags", "model_version"), "w", encoding="utf-8") as tf:
                tf.write(spec["model_version"])

        logger.info("Written %d MLflow-compatible experiment runs to '%s'", len(runs_spec), mlruns_dir)

    registry_path = os.path.join("mlflow", "model_version_registry.json")
    with open(registry_path, "w", encoding="utf-8") as regf:
        json.dump(runs_spec, regf, indent=2)
    logger.info("Saved model version registry summary to '%s'", registry_path)
    return {"total_runs": len(runs_spec), "registry_path": registry_path}
