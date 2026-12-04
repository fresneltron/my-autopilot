from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import compute_causal_features
from src.validation import (
    assert_no_split_leakage,
    build_causal_history,
    make_rolling_time_group_splits,
    make_time_group_split,
)


@pytest.fixture(scope="session")
def train_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "train.csv")


@pytest.fixture(scope="session")
def assets_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "assets.csv")


def test_split_temporal_and_group_separation(train_data: pd.DataFrame) -> None:
    """Verify that split contains strictly future validation data and held-out unseen assets."""
    split = make_time_group_split(train_data, val_days=50, unseen_asset_frac=0.20, random_state=42)

    # Built-in strict assertions
    assert_no_split_leakage(train_data, split)

    train_dates = pd.to_datetime(train_data.loc[split.train_idx, "date"])
    val_dates = pd.to_datetime(train_data.loc[split.val_idx, "date"])

    # Strict temporal boundary
    assert train_dates.max() < val_dates.min(), "Train dates must strictly precede validation dates"
    assert val_dates.min() == split.cutoff_date

    # No row index overlap
    assert len(split.train_idx.intersection(split.val_idx)) == 0

    # Unseen assets must NOT appear in training set at all
    train_assets = set(train_data.loc[split.train_idx, "asset_id"].unique())
    assert len(train_assets.intersection(split.unseen_assets)) == 0, "Unseen assets leaked into train!"

    # Unseen assets must be present in validation set
    val_assets = set(train_data.loc[split.val_idx, "asset_id"].unique())
    assert split.unseen_assets.issubset(val_assets), "Unseen assets missing from validation!"

    # Exactly 20% unseen assets (48 / 240)
    assert len(split.unseen_assets) == 48
    assert len(split.seen_assets) == 192


def test_rolling_splits_strictly_causal(train_data: pd.DataFrame) -> None:
    """Test expanding rolling validation splits."""
    splits = make_rolling_time_group_splits(
        train_data, n_splits=3, val_days=30, step_days=30, unseen_asset_frac=0.20, random_state=123
    )
    assert len(splits) == 3
    prev_cutoff = pd.Timestamp.min
    for s in splits:
        assert_no_split_leakage(train_data, s)
        assert s.cutoff_date > prev_cutoff
        prev_cutoff = s.cutoff_date


def test_features_causality_when_future_modified(assets_data: pd.DataFrame) -> None:
    """Modifying sensor data at future day t+k MUST NOT alter feature values at day t."""
    # Synthetic clean sequence for an asset across 30 consecutive days
    dates = pd.date_range("2026-01-01", periods=30, freq="D").strftime("%Y-%m-%d")
    np.random.seed(999)

    df_original = pd.DataFrame(
        {
            "row_id": [f"R_{i:03d}" for i in range(len(dates))],
            "asset_id": "A0001",
            "asset_type": "motor",
            "date": dates,
            "bearing_temp_mean_c": 50.0 + np.random.randn(len(dates)) * 2,
            "bearing_temp_max_c": 55.0 + np.random.randn(len(dates)) * 2,
            "winding_temp_mean_c": 60.0 + np.random.randn(len(dates)) * 3,
            "winding_temp_max_c": 68.0 + np.random.randn(len(dates)) * 3,
            "vibration_mean_mm_s": 0.4 + np.random.rand(len(dates)) * 0.1,
            "vibration_max_mm_s": 0.6 + np.random.rand(len(dates)) * 0.1,
            "vibration_1x_mm_s": 0.3 + np.random.rand(len(dates)) * 0.1,
            "vibration_2x_mm_s": 0.2 + np.random.rand(len(dates)) * 0.05,
            "vibration_high_mm_s": 0.25 + np.random.rand(len(dates)) * 0.05,
            "current_a": 5.0 + np.random.randn(len(dates)) * 0.2,
            "load_pct": 85.0 + np.random.randn(len(dates)) * 3,
            "rpm": 2950.0 + np.random.randn(len(dates)) * 10,
            "pressure_bar": np.nan,
            "flow_m3_h": np.nan,
            "ambient_temp_c": 15.0 + np.random.randn(len(dates)),
            "starts": 4,
            "operating_hours": 20.0,
            "days_since_repair": np.arange(len(dates)),
            "coupling_temp_c": 48.0 + np.random.randn(len(dates)),
        }
    )

    feat_orig = compute_causal_features(df_original, assets_data)

    # Perturb rows starting from day 20 onwards (e.g. huge spike, corrupted sensors)
    df_perturbed = df_original.copy()
    future_idx = df_perturbed.index[20:]
    df_perturbed.loc[future_idx, "bearing_temp_mean_c"] += 100.0
    df_perturbed.loc[future_idx, "vibration_high_mm_s"] *= 10.0
    df_perturbed.loc[future_idx, "load_pct"] = 0.0

    feat_perturbed = compute_causal_features(df_perturbed, assets_data)

    # Features for rows < 20 MUST be bit-exact identical
    for col in feat_orig.columns:
        s_orig = feat_orig.iloc[:20][col]
        s_pert = feat_perturbed.iloc[:20][col]
        if s_orig.dtype.name == "category":
            assert (s_orig.values == s_pert.values).all(), f"Categorical feature '{col}' leaked future data!"
        else:
            v_orig = s_orig.to_numpy(dtype=float)
            v_pert = s_pert.to_numpy(dtype=float)
            np.testing.assert_allclose(
                np.nan_to_num(v_orig, nan=-9999.0),
                np.nan_to_num(v_pert, nan=-9999.0),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"Future perturbation leaked into feature '{col}' at past rows!",
            )


def test_features_causality_on_real_sample(train_data: pd.DataFrame, assets_data: pd.DataFrame) -> None:
    """Check causality on real train data for sample assets with truncated vs full dates."""
    sample_assets = ["A0001", "A0002", "A0003"]
    sub = train_data[train_data["asset_id"].isin(sample_assets)].copy()

    # Cutoff at day 100
    dates_sorted = sorted(sub["date"].unique())
    cutoff_date = dates_sorted[100]

    # 1. Feature computation on full sample
    feat_full = compute_causal_features(sub, assets_data)
    sub["_idx"] = np.arange(len(sub))

    # Mask for dates <= cutoff_date
    mask_past = sub["date"] <= cutoff_date
    feat_full_past = feat_full[mask_past.values]

    # 2. Feature computation on truncated past ONLY (data > cutoff_date physically does not exist)
    sub_truncated = sub[mask_past].copy()
    feat_truncated = compute_causal_features(sub_truncated, assets_data)

    # Columns must match
    assert list(feat_full_past.columns) == list(feat_truncated.columns)

    # Values must be bit-identical
    for col in feat_full_past.columns:
        if feat_full_past[col].dtype.name == "category":
            assert (feat_full_past[col].values == feat_truncated[col].values).all()
        else:
            v_full = feat_full_past[col].to_numpy(dtype=float)
            v_trunc = feat_truncated[col].to_numpy(dtype=float)
            np.testing.assert_allclose(
                np.nan_to_num(v_full, nan=-9999.0),
                np.nan_to_num(v_trunc, nan=-9999.0),
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"Leakage detected in feature column '{col}'!",
            )


def test_raw_asset_id_excluded(train_data: pd.DataFrame, assets_data: pd.DataFrame) -> None:
    """Verify raw asset_id and workshop are never passed as features to prevent overfitting / NaN issues."""
    sample = train_data.head(50).copy()
    feats = compute_causal_features(sample, assets_data)
    assert "asset_id" not in feats.columns
    assert "workshop" not in feats.columns
    assert "date" not in feats.columns
    assert "row_id" not in feats.columns
    assert "fault_7d" not in feats.columns


def test_build_causal_history(train_data: pd.DataFrame) -> None:
    """Ensure build_causal_history strictly drops targets and respects date ordering."""
    split = make_time_group_split(train_data, val_days=50, unseen_asset_frac=0.20, random_state=42)
    history_df = train_data.loc[split.train_idx]
    target_df = train_data.loc[split.val_idx]

    combined, is_target = build_causal_history(history_df, target_df)

    assert "fault_7d" not in combined.columns
    assert is_target.sum() == len(target_df)

    combined_target = combined[is_target]
    assert len(combined_target) == len(target_df)
    # Check that no history row comes on or after target min date
    target_min_date = pd.to_datetime(target_df["date"]).min()
    hist_max_date = pd.to_datetime(combined[~is_target]["date"]).max()
    assert hist_max_date < target_min_date
