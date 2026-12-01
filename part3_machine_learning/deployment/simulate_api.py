"""Simulate sending requests to the deployment prediction service and save sample responses."""

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from app import run_inference

logger = logging.getLogger(__name__)


def run_deployment_simulation() -> list:
    sample_requests = [
        {
            "scenario": "Weekday Afternoon Rush (Cloudy)",
            "payload": {"hour": 16, "day_of_week": 2, "is_holiday": 0, "temp_k": 290.0, "clouds_all": 75, "rain_1h": 0.0, "snow_1h": 0.0, "weather_main": "Clouds"},
        },
        {
            "scenario": "Weekday Afternoon Rush (Rainy)",
            "payload": {"hour": 16, "day_of_week": 3, "is_holiday": 0, "temp_k": 286.0, "clouds_all": 90, "rain_1h": 3.2, "snow_1h": 0.0, "weather_main": "Rain"},
        },
        {
            "scenario": "Weekend Morning (Clear)",
            "payload": {"hour": 9, "day_of_week": 6, "is_holiday": 0, "temp_k": 285.0, "clouds_all": 10, "rain_1h": 0.0, "snow_1h": 0.0, "weather_main": "Clear"},
        },
    ]

    results = []
    for item in sample_requests:
        pred = run_inference(item["payload"])
        results.append({"scenario": item["scenario"], "request": item["payload"], "response": pred})

    out_path = os.path.join(os.path.dirname(__file__), "sample_api_responses.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved deployment simulation responses to '%s'", out_path)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    run_deployment_simulation()
