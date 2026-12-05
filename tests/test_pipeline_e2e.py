from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validate import validate


def test_predictions_csv_exists_and_valid() -> None:
    """Ensure predictions.csv exists and successfully passes validate.py schema and range checks."""
    pred_path = ROOT / "predictions.csv"
    test_path = ROOT / "test.csv"

    assert pred_path.exists(), "predictions.csv does not exist. Run train.py first."
    assert test_path.exists(), "test.csv is missing."

    # Validate predictions.csv
    validated_df = validate(str(pred_path), str(test_path))

    assert isinstance(validated_df, pd.DataFrame)
    assert list(validated_df.columns) == ["row_id", "risk_7d", "fault_type"]

    test_df = pd.read_csv(test_path)
    assert len(validated_df) == len(test_df), "predictions.csv must have the exact number of rows as test.csv"

    # Verify risk score range
    assert validated_df["risk_7d"].between(0.0, 1.0).all(), "risk_7d values must be between 0 and 1"

    # Verify fault types are valid codes
    valid_codes = {
        "healthy",
        "bearing_wear",
        "imbalance",
        "misalignment",
        "winding_overheat",
        "lubrication_loss",
        "overload",
        "cavitation",
    }
    assert set(validated_df["fault_type"].unique()).issubset(valid_codes), "Found invalid fault_type codes in predictions.csv"


def test_artifacts_exist() -> None:
    """Verify that required model binaries and feature columns exist in artifacts/."""
    artifacts_dir = ROOT / "artifacts"
    assert (artifacts_dir / "model_bin.joblib").exists(), "Binary model binary missing in artifacts/"
    assert (artifacts_dir / "model_mult.joblib").exists(), "Multiclass model binary missing in artifacts/"
    assert (artifacts_dir / "feature_cols.joblib").exists(), "Feature columns list missing in artifacts/"


def test_app_imports_and_helpers() -> None:
    """Verify app.py helper functions import cleanly and execute correctly."""
    import app

    # Test trend deltas computation with dummy asset id and date from load_data
    demo_df = app.demo_df
    assert not demo_df.empty, "Streamlit demo_df is empty"

    sample_asset = demo_df["asset_id"].iloc[0]
    sample_date = demo_df["date"].iloc[0]

    deltas = app.compute_trend_deltas(sample_asset, sample_date)
    assert isinstance(deltas, dict)

    # Test explanation generation
    sample_row = demo_df.iloc[0]
    ru_exp, kk_exp = app.generate_detailed_explanation(sample_row, deltas)
    assert isinstance(ru_exp, str) and len(ru_exp) > 10
    assert isinstance(kk_exp, str) and len(kk_exp) > 10
