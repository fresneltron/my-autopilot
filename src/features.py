from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SENSOR_COLS: List[str] = [
    "bearing_temp_mean_c",
    "bearing_temp_max_c",
    "winding_temp_mean_c",
    "winding_temp_max_c",
    "vibration_mean_mm_s",
    "vibration_max_mm_s",
    "vibration_1x_mm_s",
    "vibration_2x_mm_s",
    "vibration_high_mm_s",
    "current_a",
    "load_pct",
    "rpm",
    "pressure_bar",
    "flow_m3_h",
    "ambient_temp_c",
    "starts",
    "operating_hours",
    "days_since_repair",
    "coupling_temp_c",
]

ROLLING_SENSORS: List[str] = [
    "bearing_temp_mean_c",
    "bearing_temp_max_c",
    "winding_temp_mean_c",
    "vibration_mean_mm_s",
    "vibration_max_mm_s",
    "vibration_1x_mm_s",
    "vibration_2x_mm_s",
    "vibration_high_mm_s",
    "current_a",
    "load_pct",
    "pressure_bar",
    "flow_m3_h",
    "coupling_temp_c",
]

EMA_SENSORS: List[str] = [
    "vibration_mean_mm_s",
    "bearing_temp_mean_c",
    "current_a",
]

FORBIDDEN_FEATURE_COLS = frozenset(
    {
        "row_id",
        "asset_id",
        "workshop",
        "date",
        "fault_7d",
        "commissioning_date",
        "_is_target",
        "_orig_pos",
    }
)


def compute_causal_features(
    df: pd.DataFrame,
    assets_df: pd.DataFrame,
    windows: Tuple[int, ...] = (7, 14),
) -> pd.DataFrame:
    """Compute strictly causal features for every row in `df`.

    Causality guarantee:
    - All rolling, lag, diff, EMA, and expanding calculations are computed per `asset_id`
      sorted strictly by `date` ascending, using ONLY observations at or before day `t`
      (no centered windows, no bfill, no future rows, no cross-asset normalization).
    - Raw `asset_id` is excluded from returned features to prevent overfitting to seen assets.
    """
    work = df.copy()
    work["_input_pos"] = np.arange(len(work))
    work["_date_dt"] = pd.to_datetime(work["date"])

    # Merge static asset metadata (does not depend on future dates)
    asset_cols = [
        "asset_id",
        "workshop",
        "nominal_power_kw",
        "commissioning_date",
        "nominal_current_a",
        "nominal_rpm",
    ]
    work = work.merge(assets_df[asset_cols], on="asset_id", how="left")
    comm_dt = pd.to_datetime(work["commissioning_date"])
    work["asset_age_days"] = (work["_date_dt"] - comm_dt).dt.days.astype(float)

    # Sort strictly by asset_id and date ascending for causal per-asset computation
    work = work.sort_values(["asset_id", "_date_dt", "_input_pos"], kind="mergesort").reset_index(drop=True)

    new_cols: Dict[str, pd.Series] = {}

    # 1. Domain-specific instantaneous deviations (same day t only)
    new_cols["bearing_temp_over_ambient"] = work["bearing_temp_mean_c"] - work["ambient_temp_c"]
    new_cols["bearing_temp_max_over_ambient"] = work["bearing_temp_max_c"] - work["ambient_temp_c"]
    new_cols["bearing_temp_spread"] = work["bearing_temp_max_c"] - work["bearing_temp_mean_c"]
    new_cols["winding_temp_over_ambient"] = work["winding_temp_mean_c"] - work["ambient_temp_c"]
    new_cols["winding_temp_spread"] = work["winding_temp_max_c"] - work["winding_temp_mean_c"]
    new_cols["coupling_temp_over_ambient"] = work["coupling_temp_c"] - work["ambient_temp_c"]
    new_cols["coupling_minus_bearing_temp"] = work["coupling_temp_c"] - work["bearing_temp_mean_c"]

    # Deviations relative to load & nominal specs
    cur_ratio = work["current_a"] / work["nominal_current_a"].replace(0, np.nan)
    rpm_ratio = work["rpm"] / work["nominal_rpm"].replace(0, np.nan)
    load_clip = work["load_pct"].clip(lower=1.0) / 100.0
    load_clip10 = work["load_pct"].clip(lower=10.0) / 100.0

    new_cols["current_ratio_nominal"] = cur_ratio
    new_cols["rpm_ratio_nominal"] = rpm_ratio
    new_cols["current_over_load"] = cur_ratio / load_clip
    new_cols["bearing_temp_over_load"] = new_cols["bearing_temp_over_ambient"] / load_clip10
    new_cols["winding_temp_over_load"] = new_cols["winding_temp_over_ambient"] / load_clip10

    # Advanced load-normalized temperature/vibration deviations (Issue #5 requirement)
    load_pct_safe = work["load_pct"].clip(lower=1.0)
    new_cols["bearing_temp_load_norm"] = work["bearing_temp_mean_c"] / (load_pct_safe + 1.0)
    new_cols["winding_temp_load_norm"] = work["winding_temp_mean_c"] / (load_pct_safe + 1.0)
    new_cols["vibration_load_norm"] = work["vibration_mean_mm_s"] / (load_pct_safe + 1.0)

    # Vibration spectrum harmonic interaction ratios (Issue #5 requirement)
    vib_mean_safe = work["vibration_mean_mm_s"].clip(lower=1e-3)
    new_cols["vib_1x_ratio"] = work["vibration_1x_mm_s"] / vib_mean_safe
    new_cols["vib_2x_ratio"] = work["vibration_2x_mm_s"] / vib_mean_safe
    new_cols["vib_high_ratio"] = work["vibration_high_mm_s"] / vib_mean_safe
    new_cols["vib_crest_proxy"] = work["vibration_max_mm_s"] / vib_mean_safe
    new_cols["vib_harmonic_ratio"] = work["vibration_1x_mm_s"] / (work["vibration_2x_mm_s"] + 1e-5)
    new_cols["vib_2x_to_1x"] = work["vibration_2x_mm_s"] / work["vibration_1x_mm_s"].clip(lower=1e-3)

    # Pump hydraulic proxy
    new_cols["pressure_flow_ratio"] = work["pressure_bar"] / work["flow_m3_h"].clip(lower=1e-3)

    # 2. Strictly causal per-asset rolling trends (7d, 14d), EMA (span=7, 14), lags, and wear velocity
    grp = work.groupby("asset_id", sort=False)

    new_cols["asset_obs_count"] = grp.cumcount() + 1
    prev_dsr = grp["days_since_repair"].shift(1)
    new_cols["days_since_repair_diff"] = work["days_since_repair"] - prev_dsr
    new_cols["recent_repair_flag"] = (work["days_since_repair"] <= 3).astype(float)
    new_cols["cumulative_operating_hours"] = grp["operating_hours"].cumsum()

    for col in ROLLING_SENSORS:
        s_grp = grp[col]
        new_cols[f"{col}_diff1"] = work[col] - s_grp.shift(1)

        exp_mean = s_grp.expanding(min_periods=1).mean().reset_index(level=0, drop=True)
        new_cols[f"{col}_dev_exp"] = work[col] - exp_mean

        for w in windows:
            roll = s_grp.rolling(window=w, min_periods=1)
            r_mean = roll.mean().reset_index(level=0, drop=True)
            r_std = roll.std(ddof=0).reset_index(level=0, drop=True)
            new_cols[f"{col}_roll{w}_mean"] = r_mean
            new_cols[f"{col}_roll{w}_std"] = r_std
            new_cols[f"{col}_dev_roll{w}"] = work[col] - r_mean
            new_cols[f"{col}_trend{w}"] = work[col] - s_grp.shift(w)
            
            # Rolling wear velocity (rate of change over window w)
            shift_w = s_grp.shift(w)
            days_span = float(w) # approx daily steps
            new_cols[f"{col}_wear_velocity_{w}"] = (work[col] - shift_w) / days_span

    # Exponential Moving Averages (EMA span=7 and span=14) for high-variance sensors (Issue #5 requirement)
    for col in EMA_SENSORS:
        s_grp = grp[col]
        for span in (7, 14):
            ema_val = s_grp.ewm(span=span, adjust=False, min_periods=1).mean().reset_index(level=0, drop=True)
            new_cols[f"{col}_ema{span}"] = ema_val
            new_cols[f"{col}_dev_ema{span}"] = work[col] - ema_val

    for col in ["bearing_temp_over_ambient", "winding_temp_over_ambient", "coupling_temp_over_ambient"]:
        s_temp = new_cols[col]
        temp_grp = s_temp.groupby(work["asset_id"], sort=False)
        for w in windows:
            r_mean = temp_grp.rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)
            new_cols[f"{col}_roll{w}_mean"] = r_mean
            new_cols[f"{col}_dev_roll{w}"] = s_temp - r_mean

    # Add all new features at once to prevent fragmentation
    derived_df = pd.DataFrame(new_cols, index=work.index)
    work = pd.concat([work, derived_df], axis=1)

    # Restore exact original input row order
    work = work.sort_values("_input_pos", kind="mergesort").reset_index(drop=True)

    # Encode categoricals cleanly without fitting on future data (fixed category vocabularies)
    work["asset_type"] = pd.Categorical(
        work["asset_type"], categories=["motor", "pump", "fan", "gearbox"]
    )
    work["workshop"] = pd.Categorical(
        work["workshop"], categories=["Workshop_1", "Workshop_2", "Workshop_3", "Workshop_4", "Workshop_5"]
    )

    drop_cols = [c for c in work.columns if c in FORBIDDEN_FEATURE_COLS or c.startswith("_")]
    features = work.drop(columns=drop_cols)
    return features
