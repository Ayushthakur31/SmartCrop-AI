"""
Unit tests for Stage 1 crop classifier pipeline.
"""

import json
from pathlib import Path
import pandas as pd
from src.pipeline.predict import load_classifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMON_CROPS_PATH = PROJECT_ROOT / "artifacts" / "common_crops.json"


def test_classifier_output_is_common_crop():
    with open(COMMON_CROPS_PATH, "r", encoding="utf-8") as f:
        common_crops = json.load(f)

    classifier = load_classifier()

    # Sample input for Rice / Jute / Maize
    test_input = pd.DataFrame([{
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 25.0,
        "humidity": 80.0,
        "ph": 6.5,
        "rainfall": 200.0,
    }])

    prediction = classifier.predict(test_input)[0]

    assert isinstance(prediction, str)
    assert prediction in common_crops
