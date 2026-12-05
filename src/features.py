from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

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
        "_input_pos",
        "_date_dt",
    }
)


def assign_load_band(load_pct: pd.Series) -> pd.Series:
    """Partition load percentages into operational bands: low (<40%), mid (40-75%), high (>=75%)."""
    s = pd.to_numeric(load_pct, errors="coerce").fillna(50.0)
    conds = [s < 40.0, (s >= 40.0) & (s < 75.0), s >= 75.0]
    labels = ["low", "mid", "high"]
    return pd.Series(np.select(conds, labels, default="mid"), index=s.index)


def fit_asset_type_baselines(
    df: pd.DataFrame,
    assets_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute healthy reference baselines partitioned by asset_type and load_band.

    Causality guarantee:
    - Must be computed ONLY from training history prior to validation/test periods.
    - If target 'fault_7d' is available, filters to 'healthy' records.
    - Raw asset_ids are excluded; norms are aggregated by equipment type and load band.
    """
    work = df.copy()
    if "asset_type" not in work.columns and assets_df is not None:
        work = work.merge(assets_df[["asset_id", "asset_type"]], on="asset_id", how="left")

    if "fault_7d" in work.columns:
        work = work[work["fault_7d"] == "healthy"].copy()

    if "days_since_repair" in work.columns:
        stable = work[work["days_since_repair"] > 3]
        if len(stable) >= 100:
            work = stable.copy()

    if "nominal_current_a" not in work.columns and assets_df is not None:
        work = work.merge(assets_df[["asset_id", "nominal_current_a"]], on="asset_id", how="left")

    if "nominal_current_a" in work.columns:
        cur_ratio = work["current_a"] / work["nominal_current_a"].replace(0, np.nan)
    else:
        cur_ratio = work["current_a"]
    work["current_ratio_nominal"] = cur_ratio

    work["load_band"] = assign_load_band(work["load_pct"])

    metrics = [
        "bearing_temp_mean_c",
        "winding_temp_mean_c",
        "vibration_mean_mm_s",
        "vibration_high_mm_s",
        "current_ratio_nominal",
        "coupling_temp_c",
    ]

    band_stats: Dict[str, Dict[str, float]] = {}
    type_stats: Dict[str, Dict[str, float]] = {}
    global_stats: Dict[str, float] = {}

    for m in metrics:
        if m in work.columns:
            s_clean = work[m].dropna()
            g_med = float(s_clean.median()) if len(s_clean) > 0 else 0.0
            g_q25 = float(s_clean.quantile(0.25)) if len(s_clean) > 0 else 0.0
            g_q75 = float(s_clean.quantile(0.75)) if len(s_clean) > 0 else 1.0
            global_stats[f"{m}_median"] = g_med
            global_stats[f"{m}_iqr"] = max(g_q75 - g_q25, 1e-3)

            type_grp = work.groupby("asset_type", observed=False)[m]
            t_med = {str(k): float(v) for k, v in type_grp.median().to_dict().items()}
            t_q25 = {str(k): float(v) for k, v in type_grp.quantile(0.25).to_dict().items()}
            t_q75 = {str(k): float(v) for k, v in type_grp.quantile(0.75).to_dict().items()}
            type_stats[f"{m}_median"] = t_med
            type_stats[f"{m}_iqr"] = {
                k: max(t_q75.get(k, 1.0) - t_q25.get(k, 0.0), 1e-3) for k in t_med
            }

            band_grp = work.groupby(["asset_type", "load_band"], observed=False)[m]
            b_med = {f"{k[0]}___{k[1]}": float(v) for k, v in band_grp.median().to_dict().items()}
            b_q25 = {f"{k[0]}___{k[1]}": float(v) for k, v in band_grp.quantile(0.25).to_dict().items()}
            b_q75 = {f"{k[0]}___{k[1]}": float(v) for k, v in band_grp.quantile(0.75).to_dict().items()}
            band_stats[f"{m}_median"] = b_med
            band_stats[f"{m}_iqr"] = {
                k: max(b_q75.get(k, 1.0) - b_q25.get(k, 0.0), 1e-3) for k in b_med
            }

    return {
        "band_stats": band_stats,
        "type_stats": type_stats,
        "global_stats": global_stats,
    }


def compute_causal_features(
    df: pd.DataFrame,
    assets_df: pd.DataFrame,
    windows: Tuple[int, ...] = (7, 14),
    type_baselines: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Compute strictly causal features for every row in `df`.

    Causality guarantee:
    - All rolling, lag, diff, EMA, and expanding calculations are computed per `asset_id`
      sorted strictly by `date` ascending, using ONLY observations at or before day `t`
      (no centered windows, no bfill, no future rows, no cross-asset normalization).
    - Raw `asset_id` is excluded from returned features to prevent overfitting to seen assets.
    - Causal asset-type baselines are normalized against prior reference norms without future leakage.
    - Cold-start depth indicator (`history_depth_days`, `is_cold_start`) provides explicit routing
      for assets with <= 7 days of observation.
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

    # Load-normalized temperature/vibration deviations
    load_pct_safe = work["load_pct"].clip(lower=1.0)
    new_cols["bearing_temp_load_norm"] = work["bearing_temp_mean_c"] / (load_pct_safe + 1.0)
    new_cols["winding_temp_load_norm"] = work["winding_temp_mean_c"] / (load_pct_safe + 1.0)
    new_cols["vibration_load_norm"] = work["vibration_mean_mm_s"] / (load_pct_safe + 1.0)

    # Vibration spectrum harmonic interaction ratios
    vib_mean_safe = work["vibration_mean_mm_s"].clip(lower=1e-3)
    new_cols["vib_1x_ratio"] = work["vibration_1x_mm_s"] / vib_mean_safe
    new_cols["vib_2x_ratio"] = work["vibration_2x_mm_s"] / vib_mean_safe
    new_cols["vib_high_ratio"] = work["vibration_high_mm_s"] / vib_mean_safe
    new_cols["vib_crest_proxy"] = work["vibration_max_mm_s"] / vib_mean_safe
    new_cols["vib_harmonic_ratio"] = work["vibration_1x_mm_s"] / (work["vibration_2x_mm_s"] + 1e-5)
    new_cols["vib_2x_to_1x"] = work["vibration_2x_mm_s"] / work["vibration_1x_mm_s"].clip(lower=1e-3)

    # Pump hydraulic proxy
    new_cols["pressure_flow_ratio"] = work["pressure_bar"] / work["flow_m3_h"].clip(lower=1e-3)

    # 2. Causal Asset-Type Operating Baselines & Deviations (Issue #13 Requirement)
    baselines = type_baselines
    if baselines is None:
        art_path = ROOT / "artifacts" / "type_baselines.joblib"
        if art_path.exists():
            baselines = joblib.load(art_path)
        else:
            baselines = fit_asset_type_baselines(work, assets_df)

    load_band_series = assign_load_band(work["load_pct"])
    type_band_key = work["asset_type"].astype(str) + "___" + load_band_series.astype(str)
    type_key = work["asset_type"].astype(str)

    def _get_baseline_stat(stat_dict_name: str, metric_name: str, suffix: str = "median") -> pd.Series:
        stat_name = f"{metric_name}_{suffix}"
        b_dict = baselines.get("band_stats", {}).get(stat_name, {})
        t_dict = baselines.get("type_stats", {}).get(stat_name, {})
        g_val = baselines.get("global_stats", {}).get(stat_name, 0.0)

        mapped_band = type_band_key.map(b_dict)
        mapped_type = type_key.map(t_dict)
        return mapped_band.fillna(mapped_type).fillna(g_val).astype(float)

    # Derived asset-type baselines
    b_temp_med = _get_baseline_stat("band_stats", "bearing_temp_mean_c", "median")
    b_temp_iqr = _get_baseline_stat("band_stats", "bearing_temp_mean_c", "iqr")
    new_cols["bearing_temp_type_dev"] = work["bearing_temp_mean_c"] - b_temp_med
    new_cols["bearing_temp_type_zscore"] = new_cols["bearing_temp_type_dev"] / np.clip(b_temp_iqr, 1e-2, None)

    w_temp_med = _get_baseline_stat("band_stats", "winding_temp_mean_c", "median")
    w_temp_iqr = _get_baseline_stat("band_stats", "winding_temp_mean_c", "iqr")
    new_cols["winding_temp_type_dev"] = work["winding_temp_mean_c"] - w_temp_med
    new_cols["winding_temp_type_zscore"] = new_cols["winding_temp_type_dev"] / np.clip(w_temp_iqr, 1e-2, None)

    vib_high_med = _get_baseline_stat("band_stats", "vibration_high_mm_s", "median")
    vib_high_iqr = _get_baseline_stat("band_stats", "vibration_high_mm_s", "iqr")
    new_cols["vibration_high_type_ratio"] = work["vibration_high_mm_s"] / np.clip(vib_high_med, 1e-3, None)
    new_cols["vibration_high_type_dev"] = work["vibration_high_mm_s"] - vib_high_med

    cur_ratio_med = _get_baseline_stat("band_stats", "current_ratio_nominal", "median")
    new_cols["current_ratio_type_dev"] = cur_ratio - cur_ratio_med

    vib_mean_med = _get_baseline_stat("band_stats", "vibration_mean_mm_s", "median")
    vib_mean_iqr = _get_baseline_stat("band_stats", "vibration_mean_mm_s", "iqr")
    new_cols["vibration_mean_type_dev"] = work["vibration_mean_mm_s"] - vib_mean_med
    new_cols["vibration_mean_type_ratio"] = work["vibration_mean_mm_s"] / np.clip(vib_mean_med, 1e-3, None)
    new_cols["vibration_mean_type_zscore"] = new_cols["vibration_mean_type_dev"] / np.clip(vib_mean_iqr, 1e-3, None)

    coupling_med = _get_baseline_stat("band_stats", "coupling_temp_c", "median")
    new_cols["coupling_temp_type_dev"] = work["coupling_temp_c"] - coupling_med

    # 3. Strictly causal per-asset rolling trends (7d, 14d), EMA, lags, and wear velocity
    grp = work.groupby("asset_id", sort=False)

    new_cols["asset_obs_count"] = grp.cumcount() + 1
    new_cols["history_depth_days"] = new_cols["asset_obs_count"].copy()
    new_cols["is_cold_start"] = (new_cols["history_depth_days"] <= 7).astype(float)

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

            shift_w = s_grp.shift(w)
            days_span = float(w)
            new_cols[f"{col}_wear_velocity_{w}"] = (work[col] - shift_w) / days_span

    # Exponential Moving Averages (EMA span=7 and span=14) for high-variance sensors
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
