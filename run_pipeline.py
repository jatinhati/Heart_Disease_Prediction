#!/usr/bin/env python3
# =============================================================================
# Entry Point — Heart Disease Prediction Pipeline
# =============================================================================
# Usage:
#   python run_pipeline.py              # Run full training pipeline
#   python run_pipeline.py --skip-eda   # Skip EDA plots (for faster runs)
#
# This script sets up logging and invokes the pipeline orchestrator.

import argparse
import logging
import sys

from training.config import LOG_LEVEL, LOG_FORMAT
from training.pipeline import run_pipeline


def setup_logging() -> None:
    """Configure logging to both console and file."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("pipeline.log", mode="w"),
        ],
    )
    # Suppress verbose third-party logs
    for name in ["shap", "matplotlib", "urllib3", "xgb"]:
        logging.getLogger(name).setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Heart Disease Prediction — ML Training Pipeline",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA visualizations to speed up pipeline",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Heart Disease Prediction Pipeline — Starting")

    args = parse_args()

    try:
        run_pipeline()
    except Exception as e:
        logger.critical("Pipeline failed: %s", str(e), exc_info=True)
        sys.exit(1)

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
