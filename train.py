from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, f1_score

from src.features import compute_causal_features
from src.validation import (
    make_time_group_split,
    build_causal_history,
    evaluate_predictions,
    CODES,
    FAULT_CODES,
)
from validate import validate


def main() -> None:
    print("Loading data...")
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")
    assets_df = pd.read_csv(ROOT / "assets.csv")

    # 1. Create honest validation split (val_days=50, 20% unseen assets)
    print("Creating honest time-group split...")
    split = make_time_group_split(train_df, val_days=50, unseen_asset_frac=0.20, random_state=42)
    history_df = train_df.loc[split.train_idx]
    val_target_df = train_df.loc[split.val_idx]

    # 2. Build causal history and compute features for Validation evaluation
    print("Computing causal features for validation...")
    val_combined, val_is_target = build_causal_history(history_df, val_target_df)
    val_features_all = compute_causal_features(val_combined, assets_df)
    
    val_feat = val_features_all[val_is_target].copy()
    val_labels = val_target_df.reset_index(drop=True).copy()

    # Feature columns
    drop_feat_cols = ["row_id", "date", "fault_7d"]
    feature_cols = [c for c in val_feat.columns if c not in drop_feat_cols]
    print(f"Number of features: {len(feature_cols)}")

    # 3. Train full model on all training data for final test prediction
    print("Preparing full training features...")
    full_train_feat = compute_causal_features(train_df, assets_df)
    
    y_bin_train = (train_df["fault_7d"] != "healthy").astype(int)
    
    code_to_int = {code: i for i, code in enumerate(CODES)}
    int_to_code = {i: code for i, code in enumerate(CODES)}
    
    y_mult_train = train_df["fault_7d"].map(code_to_int).astype(int)

    pos_weight = (len(train_df) - y_bin_train.sum()) / max(y_bin_train.sum(), 1)
    print(f"Binary positive weight: {pos_weight:.2f}")

    X_train = full_train_feat[feature_cols]
    X_val = val_feat[feature_cols]
    
    y_bin_val = (val_labels["fault_7d"] != "healthy").astype(int)
    y_mult_val = val_labels["fault_7d"].map(code_to_int).astype(int)

    print("Training LightGBM Binary Model (risk_7d) with optimized tuning...")
    bin_params = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "n_estimators": 1200,
        "learning_rate": 0.025,
        "num_leaves": 63,
        "max_depth": 7,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": pos_weight,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model_bin = lgb.LGBMClassifier(**bin_params)
    model_bin.fit(
        X_train,
        y_bin_train,
        eval_set=[(X_val, y_bin_val)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )

    val_risk = model_bin.predict_proba(X_val)[:, 1]
    val_ap = average_precision_score(y_bin_val, val_risk)
    print(f"Validation AP (risk_7d): {val_ap:.6f}")

    print("Training LightGBM Multiclass Model (fault_7d) with optimized tuning...")
    class_counts = y_mult_train.value_counts().to_dict()
    total_samples = len(y_mult_train)
    n_classes = len(CODES)
    
    class_weights = {}
    for c_idx in range(n_classes):
        cnt = class_counts.get(c_idx, 1)
        class_weights[c_idx] = total_samples / (n_classes * cnt)
    
    sample_weights_train = y_mult_train.map(class_weights).to_numpy()

    mult_params = {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "n_estimators": 1200,
        "learning_rate": 0.025,
        "num_leaves": 63,
        "max_depth": 7,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model_mult = lgb.LGBMClassifier(**mult_params)
    model_mult.fit(
        X_train,
        y_mult_train,
        sample_weight=sample_weights_train,
        eval_set=[(X_val, y_mult_val)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )

    val_mult_proba = model_mult.predict_proba(X_val)
    
    fault_proba = val_mult_proba[:, 1:] # shape (N, 7)
    best_fault_idx = np.argmax(fault_proba, axis=1) + 1 # 1..7
    val_fault_codes_pred = pd.Series(best_fault_idx).map(int_to_code)
    
    threshold = 0.40
    val_fault_type_pred = val_fault_codes_pred.where(val_risk >= threshold, "healthy")
    
    val_preds_df = pd.DataFrame({
        "row_id": val_labels["row_id"],
        "risk_7d": val_risk,
        "fault_type": val_fault_type_pred,
    })

    val_metrics = evaluate_predictions(val_labels, val_preds_df, seen_mask=pd.Series(split.val_seen_mask, index=split.val_idx))
    print("\n=== Model Validation Metrics ===")
    print(f"AP: {val_metrics['ap']:.6f} | Macro-F1: {val_metrics['macro_f1']:.6f}")
    if "seen_ap" in val_metrics:
        print(f"Seen AP: {val_metrics['seen_ap']:.6f} | Seen Macro-F1: {val_metrics['seen_macro_f1']:.6f}")
    if "unseen_ap" in val_metrics:
        print(f"Unseen AP: {val_metrics['unseen_ap']:.6f} | Unseen Macro-F1: {val_metrics['unseen_macro_f1']:.6f}")
    print("Per-class F1:", val_metrics["per_class_f1"])

    # 4. Generate predictions for test.csv
    print("\nGenerating predictions for test.csv...")
    test_combined, test_is_target = build_causal_history(train_df, test_df)
    test_features_all = compute_causal_features(test_combined, assets_df)
    test_feat = test_features_all[test_is_target].copy()

    X_test = test_feat[feature_cols]

    test_risk = model_bin.predict_proba(X_test)[:, 1]
    test_mult_proba = model_mult.predict_proba(X_test)
    test_fault_proba = test_mult_proba[:, 1:]
    test_best_fault_idx = np.argmax(test_fault_proba, axis=1) + 1
    test_fault_codes_pred = pd.Series(test_best_fault_idx).map(int_to_code)

    test_fault_type_pred = test_fault_codes_pred.where(test_risk >= threshold, "healthy")

    test_preds_df = pd.DataFrame({
        "row_id": test_df["row_id"],
        "risk_7d": test_risk,
        "fault_type": test_fault_type_pred,
    })

    predictions_path = ROOT / "predictions.csv"
    test_preds_df.to_csv(predictions_path, index=False)
    print(f"Saved predictions to {predictions_path}")

    # Validate output format
    validate(str(predictions_path), str(ROOT / "test.csv"))
    print("predictions.csv validated successfully by validate.py!")

    # Save models and metadata
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(model_bin, artifacts_dir / "model_bin.joblib")
    joblib.dump(model_mult, artifacts_dir / "model_mult.joblib")
    joblib.dump(feature_cols, artifacts_dir / "feature_cols.joblib")

    metrics_report = {
        "val_metrics": val_metrics,
        "threshold": threshold,
    }
    with open(artifacts_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    print("Models and artifacts saved successfully.")


if __name__ == "__main__":
    main()
