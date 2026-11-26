"""
Data Preprocessing & Common Crop Identification Module.

Loads both datasets, normalizes crop names, identifies common crops,
saves common crop artifacts, and filters recommendation dataset to match available yield crops.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.data.crop_mapping import normalize_crop_name

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load crop recommendation and crop yield datasets."""
    rec_path = DATA_DIR / "Crop_recommendation.csv"
    yield_path = DATA_DIR / "crop_yield.csv"

    if not rec_path.exists():
        raise FileNotFoundError(f"Recommendation dataset not found at {rec_path}")
    if not yield_path.exists():
        raise FileNotFoundError(f"Yield dataset not found at {yield_path}")

    rec_df = pd.read_csv(rec_path)
    yield_df = pd.read_csv(yield_path)

    logger.info("Loaded recommendation dataset: %d rows, %d cols", len(rec_df), len(rec_df.columns))
    logger.info("Loaded yield dataset: %d rows, %d cols", len(yield_df), len(yield_df.columns))

    return rec_df, yield_df


def process_and_find_common_crops(
    rec_df: pd.DataFrame, yield_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Normalize crop names in both datasets, map them to canonical names,
    find common crops, print summary stats, save common_crops.json,
    and filter recommendation dataset.
    """
    # 1. Normalize recommendation crop names
    rec_df = rec_df.copy()
    rec_df["label_raw"] = rec_df["label"]
    rec_df["label"] = rec_df["label_raw"].apply(normalize_crop_name)

    # 2. Normalize yield dataset crop names
    yield_df = yield_df.copy()
    yield_df["Crop_raw"] = yield_df["Crop"]
    yield_df["Crop"] = yield_df["Crop_raw"].apply(normalize_crop_name)

    rec_crops = sorted(rec_df["label"].unique().tolist())
    yield_crops = sorted(yield_df["Crop"].unique().tolist())

    rec_set = set(rec_crops)
    yield_set = set(yield_crops)

    common_crops = sorted(list(rec_set.intersection(yield_set)))
    rec_only_crops = sorted(list(rec_set - yield_set))
    yield_only_crops = sorted(list(yield_set - rec_set))

    # Print summary statistics as specified in requirements
    print("=" * 60)
    print("CROP DATASET INTERSECTION ANALYSIS")
    print("=" * 60)
    print(f"Recommendation dataset crops ({len(rec_crops)}): {rec_crops}\n")
    print(f"Yield dataset crops ({len(yield_crops)}): {yield_crops}\n")
    print(f"Common crops ({len(common_crops)}): {common_crops}\n")
    print(f"Recommendation-only crops ({len(rec_only_crops)}): {rec_only_crops}\n")
    print(f"Yield-only crops ({len(yield_only_crops)}): {yield_only_crops}")
    print("=" * 60)

    # Save artifacts/common_crops.json
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "common_crops.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(common_crops, f, indent=4)
    logger.info("Saved common crops list to %s", json_path)

    # Filter classification dataset to common crops only
    rec_df_filtered = rec_df[rec_df["label"].isin(common_crops)].copy()
    logger.info(
        "Filtered recommendation dataset from %d rows to %d rows across %d common crops.",
        len(rec_df),
        len(rec_df_filtered),
        len(common_crops),
    )

    return rec_df_filtered, yield_df, common_crops


def get_preprocessed_data() -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Convenience function to load, process, and return preprocessed datasets."""
    rec_df, yield_df = load_datasets()
    return process_and_find_common_crops(rec_df, yield_df)


if __name__ == "__main__":
    get_preprocessed_data()
