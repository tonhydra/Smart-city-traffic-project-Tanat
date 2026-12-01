"""Master entry-point script running all Part 3 ML, DL, MLOps, and Recommendation tasks."""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "recommendation_system"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "deployment"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "monitoring"))

from train_supervised import configure_logging, run_supervised_training
from unsupervised_analysis import run_unsupervised_analysis
from dl_and_explainability import run_dl_and_explainability
from mlflow_tracking import log_experiments_to_mlflow
from recommender import recommend_travel_window
from simulate_api import run_deployment_simulation
from drift_monitor import run_monitoring_simulation

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging(log_file="part3_pipeline.log")
    logger.info("=== Starting Part 3 Intelligent Mobility AI Pipeline ===")

    sup_res = run_supervised_training()
    run_unsupervised_analysis()
    dl_res = run_dl_and_explainability()
    log_experiments_to_mlflow(sup_res, dl_res)
    recommend_travel_window(day_type="weekday", weather="Clear", temp_c=18.0)
    recommend_travel_window(day_type="weekend", weather="Clouds", temp_c=15.0)
    run_deployment_simulation()
    run_monitoring_simulation()

    logger.info("=== Completed All Part 3 Tasks Successfully ===")


if __name__ == "__main__":
    main()
