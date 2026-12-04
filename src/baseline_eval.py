from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.validation import evaluate_predictions, make_time_group_split
from validate import validate


def predict_baseline(df: pd.DataFrame, assets_df: pd.DataFrame) -> pd.DataFrame:
    """Exact rule-based heuristic from baseline/predict.py."""
    x = df.merge(assets_df[["asset_id", "nominal_current_a"]], on="asset_id", how="left")
    s = pd.DataFrame(
        {
            "bearing_wear": (x.vibration_high_mm_s - 0.4) / 2 + (x.bearing_temp_mean_c - 65) / 30,
            "imbalance": (x.vibration_1x_mm_s - 0.5) / 2,
            "misalignment": (x.vibration_2x_mm_s - 0.4) / 2 + (x.coupling_temp_c - 60) / 30,
            "winding_overheat": (x.winding_temp_mean_c - 75) / 35,
            "lubrication_loss": (x.bearing_temp_mean_c - 75) / 25 - x.vibration_mean_mm_s / 3,
            "overload": (x.load_pct - 100) / 30 + (x.current_a / x.nominal_current_a - 1),
            "cavitation": (8 - x.pressure_bar) / 5 + (0.16 - x.flow_m3_h) * 5 + x.vibration_high_mm_s / 3,
        }
    ).fillna(-5)
    risk = 1.0 / (1.0 + np.exp(-4.0 * (s.max(axis=1) - 0.8)))
    fault_type = s.idxmax(axis=1).where(risk >= 0.5, "healthy")
    return pd.DataFrame({"row_id": x["row_id"], "risk_7d": risk, "fault_type": fault_type})


def main() -> None:
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")
    assets_df = pd.read_csv(ROOT / "assets.csv")

    # 1. Validate baseline on test.csv
    test_preds = predict_baseline(test_df, assets_df)
    test_preds_path = ROOT / "baseline_predictions.csv"
    test_preds.to_csv(test_preds_path, index=False)
    validate(str(test_preds_path), str(ROOT / "test.csv"))
    print("baseline_predictions.csv validated OK.")

    # 2. Honest time-based + group-aware validation split
    split = make_time_group_split(train_df, val_days=50, unseen_asset_frac=0.20, random_state=42)
    val_df = train_df.loc[split.val_idx].copy()
    val_preds = predict_baseline(val_df, assets_df)

    # Full train baseline metrics
    full_train_preds = predict_baseline(train_df, assets_df)
    full_metrics = evaluate_predictions(train_df, full_train_preds)

    # Val metrics (overall, seen, unseen)
    val_metrics = evaluate_predictions(val_df, val_preds, seen_mask=split.val_seen_mask)

    report = {
        "split": {
            "cutoff_date": str(split.cutoff_date.date()),
            "train_rows": int(len(split.train_idx)),
            "val_rows": int(len(split.val_idx)),
            "n_seen_assets": int(len(split.seen_assets)),
            "n_unseen_assets": int(len(split.unseen_assets)),
        },
        "baseline_full_train": full_metrics,
        "baseline_val": val_metrics,
    }

    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    with open(artifacts_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Honest Validation Split ===")
    print(f"Cutoff date: {split.cutoff_date.date()}")
    print(f"Train rows: {len(split.train_idx)} | Val rows: {len(split.val_idx)}")
    print(f"Seen assets: {len(split.seen_assets)} | Unseen assets: {len(split.unseen_assets)}")

    print("\n=== Baseline Metrics (Full Train) ===")
    print(f"AP: {full_metrics['ap']:.6f} | Macro-F1: {full_metrics['macro_f1']:.6f}")

    print("\n=== Baseline Metrics (Honest Validation) ===")
    print(
        f"Overall -> AP: {val_metrics['ap']:.6f} | Macro-F1: {val_metrics['macro_f1']:.6f} "
        f"(faulty={val_metrics['n_faulty']})"
    )
    print(
        f"Seen    -> AP: {val_metrics['seen_ap']:.6f} | Macro-F1: {val_metrics['seen_macro_f1']:.6f} "
        f"(faulty={val_metrics['seen_faulty']})"
    )
    print(
        f"Unseen  -> AP: {val_metrics['unseen_ap']:.6f} | Macro-F1: {val_metrics['unseen_macro_f1']:.6f} "
        f"(faulty={val_metrics['unseen_faulty']})"
    )
    print("Per-class F1:", val_metrics["per_class_f1"])


if __name__ == "__main__":
    main()
