from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

CODES: List[str] = [
    "healthy",
    "bearing_wear",
    "imbalance",
    "misalignment",
    "winding_overheat",
    "lubrication_loss",
    "overload",
    "cavitation",
]
FAULT_CODES: List[str] = CODES[1:]


@dataclass(frozen=True)
class TimeGroupSplit:
    """Honest time-based + group-aware train/validation split."""

    train_idx: pd.Index
    val_idx: pd.Index
    cutoff_date: pd.Timestamp
    unseen_assets: frozenset[str]
    seen_assets: frozenset[str]
    val_seen_mask: pd.Series
    val_unseen_mask: pd.Series


def make_time_group_split(
    df: pd.DataFrame,
    val_days: int = 50,
    unseen_asset_frac: float = 0.20,
    random_state: int = 42,
    date_col: str = "date",
    asset_col: str = "asset_id",
    group_col: str = "asset_type",
) -> TimeGroupSplit:
    """Split df into train (early period, seen assets only) and val (late period, seen + unseen assets).

    This mirrors the real test set structure:
    - Validation is strictly in the future relative to training (`date >= cutoff_date`).
    - ~20% of assets (stratified by `asset_type`) are completely held out from training
      so the model is evaluated on both seen assets continuing in time and unseen assets.
    """
    if val_days <= 0:
        raise ValueError("val_days must be positive")
    if not (0.0 <= unseen_asset_frac < 1.0):
        raise ValueError("unseen_asset_frac must be in [0, 1)")

    dates = pd.to_datetime(df[date_col])
    max_date = dates.max()
    min_date = dates.min()
    cutoff_date = max_date - pd.Timedelta(days=val_days - 1)
    if cutoff_date <= min_date:
        raise ValueError(
            f"val_days={val_days} leaves no training dates (min={min_date.date()}, max={max_date.date()})"
        )

    asset_meta = (
        df[[asset_col, group_col]]
        .drop_duplicates()
        .sort_values(asset_col)
        .reset_index(drop=True)
    )
    rng = np.random.RandomState(random_state)
    unseen_list: List[str] = []
    if unseen_asset_frac > 0:
        for _, grp in asset_meta.groupby(group_col, sort=True):
            n_unseen = int(round(len(grp) * unseen_asset_frac))
            n_unseen = min(max(n_unseen, 0), len(grp) - 1)
            if n_unseen > 0:
                chosen = rng.choice(grp[asset_col].to_numpy(), size=n_unseen, replace=False)
                unseen_list.extend(chosen.tolist())

    unseen_assets = frozenset(unseen_list)
    all_assets = frozenset(asset_meta[asset_col].tolist())
    seen_assets = all_assets - unseen_assets

    is_val_date = dates >= cutoff_date
    is_unseen_asset = df[asset_col].isin(unseen_assets)

    train_mask = (~is_val_date) & (~is_unseen_asset)
    val_mask = is_val_date

    train_idx = df.index[train_mask]
    val_idx = df.index[val_mask]

    val_df_assets = df.loc[val_idx, asset_col]
    val_unseen_mask = val_df_assets.isin(unseen_assets)
    val_seen_mask = ~val_unseen_mask

    split = TimeGroupSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        cutoff_date=cutoff_date,
        unseen_assets=unseen_assets,
        seen_assets=seen_assets,
        val_seen_mask=val_seen_mask,
        val_unseen_mask=val_unseen_mask,
    )
    assert_no_split_leakage(df, split, date_col=date_col, asset_col=asset_col)
    return split


def assert_no_split_leakage(
    df: pd.DataFrame,
    split: TimeGroupSplit,
    date_col: str = "date",
    asset_col: str = "asset_id",
) -> None:
    """Verify strict temporal and unseen-asset separation between train and val."""
    train_df = df.loc[split.train_idx]
    val_df = df.loc[split.val_idx]

    if len(train_df) == 0 or len(val_df) == 0:
        raise AssertionError("Train and val splits must both be non-empty")

    train_dates = pd.to_datetime(train_df[date_col])
    val_dates = pd.to_datetime(val_df[date_col])
    if train_dates.max() >= val_dates.min():
        raise AssertionError(
            f"Temporal leakage: train max date {train_dates.max()} >= val min date {val_dates.min()}"
        )

    overlap_idx = split.train_idx.intersection(split.val_idx)
    if len(overlap_idx) > 0:
        raise AssertionError(f"Index overlap between train and val: {len(overlap_idx)} rows")

    if "row_id" in df.columns:
        row_overlap = set(train_df["row_id"]).intersection(set(val_df["row_id"]))
        if row_overlap:
            raise AssertionError(f"row_id overlap between train and val: {len(row_overlap)}")

    train_assets = set(train_df[asset_col].unique())
    leaked_unseen = train_assets.intersection(split.unseen_assets)
    if leaked_unseen:
        raise AssertionError(f"Unseen assets present in train: {sorted(leaked_unseen)[:5]}")


def make_rolling_time_group_splits(
    df: pd.DataFrame,
    n_splits: int = 3,
    val_days: int = 40,
    step_days: int = 40,
    unseen_asset_frac: float = 0.20,
    random_state: int = 42,
    date_col: str = "date",
    asset_col: str = "asset_id",
    group_col: str = "asset_type",
) -> List[TimeGroupSplit]:
    """Generate expanding-window time + group splits for multi-fold validation."""
    dates = pd.to_datetime(df[date_col])
    max_date = dates.max()
    splits: List[TimeGroupSplit] = []

    for fold in range(n_splits):
        fold_end = max_date - pd.Timedelta(days=fold * step_days)
        sub_df = df[dates <= fold_end]
        split = make_time_group_split(
            sub_df,
            val_days=val_days,
            unseen_asset_frac=unseen_asset_frac,
            random_state=random_state + fold,
            date_col=date_col,
            asset_col=asset_col,
            group_col=group_col,
        )
        splits.append(split)

    return list(reversed(splits))


def build_causal_history(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    date_col: str = "date",
    asset_col: str = "asset_id",
    target_col: str = "fault_7d",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Combine past history and target period for strictly causal rolling feature computation.

    Rules enforced:
    1. Target column (`fault_7d`) is dropped from history_df so it can never leak into features.
    2. Only history rows strictly BEFORE `min(target_df.date)` are included.
    3. Only assets present in `target_df` (specifically seen assets) keep their history;
       assets in `target_df` absent from `history_df` start cold from `min(target_df.date)`.
    4. Returns `(combined_df, is_target_mask)` so callers can compute causal features on
       `combined_df` and slice back `is_target_mask` in exact `target_df` order.
    """
    target_min_date = pd.to_datetime(target_df[date_col]).min()
    hist_dates = pd.to_datetime(history_df[date_col])
    hist_assets = set(history_df[asset_col].unique())
    target_assets = set(target_df[asset_col].unique())
    seen_target_assets = hist_assets.intersection(target_assets)

    hist_filtered = history_df[
        (hist_dates < target_min_date) & (history_df[asset_col].isin(seen_target_assets))
    ].copy()
    if target_col in hist_filtered.columns:
        hist_filtered = hist_filtered.drop(columns=[target_col])

    tgt_clean = target_df.copy()
    if target_col in tgt_clean.columns:
        tgt_clean = tgt_clean.drop(columns=[target_col])

    hist_filtered["_is_target"] = False
    tgt_clean["_is_target"] = True
    tgt_clean["_orig_pos"] = np.arange(len(tgt_clean))
    hist_filtered["_orig_pos"] = -1

    combined = pd.concat([hist_filtered, tgt_clean], ignore_index=True)
    is_target = combined["_is_target"].copy()
    return combined, is_target


def evaluate_predictions(
    labels_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    target_col: str = "fault_7d",
    seen_mask: Optional[pd.Series] = None,
) -> dict:
    """Compute exact competition metrics (AP and Macro-F1 on faulty rows) plus optional breakdowns."""
    merged = labels_df[["row_id", target_col]].merge(preds_df, on="row_id", validate="one_to_one")
    y_bin = merged[target_col] != "healthy"
    ap = float(average_precision_score(y_bin, merged["risk_7d"]))
    macro_f1 = float(
        f1_score(
            merged.loc[y_bin, target_col],
            merged.loc[y_bin, "fault_type"],
            labels=FAULT_CODES,
            average="macro",
            zero_division=0,
        )
    )
    per_class_f1 = f1_score(
        merged.loc[y_bin, target_col],
        merged.loc[y_bin, "fault_type"],
        labels=FAULT_CODES,
        average=None,
        zero_division=0,
    )
    result = {
        "ap": ap,
        "macro_f1": macro_f1,
        "n_rows": int(len(merged)),
        "n_faulty": int(y_bin.sum()),
        "per_class_f1": {code: float(score) for code, score in zip(FAULT_CODES, per_class_f1)},
    }


    if seen_mask is not None:
        if isinstance(seen_mask, pd.Series):
            if seen_mask.index.equals(labels_df.index):
                aligned_seen = seen_mask.to_numpy(dtype=bool)
            elif len(seen_mask) == len(labels_df):
                aligned_seen = np.asarray(seen_mask, dtype=bool)
            else:
                aligned_seen = seen_mask.reindex(labels_df.index).fillna(False).to_numpy(dtype=bool)
        else:
            aligned_seen = np.asarray(seen_mask, dtype=bool)

        for label, sub_mask in [("seen", aligned_seen), ("unseen", ~aligned_seen)]:
            sub_bin = y_bin.to_numpy() & sub_mask
            sub_all = sub_mask
            n_sub_faulty = int(sub_bin.sum())
            result[f"{label}_rows"] = int(sub_all.sum())
            result[f"{label}_faulty"] = n_sub_faulty
            if sub_all.sum() > 0 and n_sub_faulty > 0:
                sub_ap = float(average_precision_score(y_bin[sub_all], merged.loc[sub_all, "risk_7d"]))
                sub_f1 = float(f1_score(merged.loc[sub_bin, target_col], merged.loc[sub_bin, "fault_type"], labels=FAULT_CODES, average="macro", zero_division=0))
                result[f"{label}_ap"] = sub_ap
                result[f"{label}_macro_f1"] = sub_f1
    return result
