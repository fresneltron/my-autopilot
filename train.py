from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from src.features import compute_causal_features, fit_asset_type_baselines
from src.validation import (
    CODES,
    FAULT_CODES,
    build_causal_history,
    evaluate_predictions,
    make_time_group_split,
)
from validate import validate


def main() -> None:
    print("Loading data...")
    train_df = pd.read_csv(ROOT / "train.csv")
    test_df = pd.read_csv(ROOT / "test.csv")
    assets_df = pd.read_csv(ROOT / "assets.csv")

    code_to_int = {code: i for i, code in enumerate(CODES)}
    int_to_code = {i: code for i, code in enumerate(CODES)}

    # =========================================================================
    # STAGE 1: Honest Out-of-Sample Validation & Threshold Tuning
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 1: Honest Out-of-Sample Validation & Threshold Tuning")
    print("=" * 70)

    print("Creating honest time-group split (val_days=50, unseen_asset_frac=0.20)...")
    split = make_time_group_split(train_df, val_days=50, unseen_asset_frac=0.20, random_state=42)
    history_df = train_df.loc[split.train_idx].copy().reset_index(drop=True)
    val_target_df = train_df.loc[split.val_idx].copy().reset_index(drop=True)

    print(f"Training split rows: {len(history_df)} (Seen assets: {len(split.seen_assets)})")
    print(f"Validation split rows: {len(val_target_df)} (Unseen assets: {len(split.unseen_assets)})")

    # Fit asset-type reference baselines strictly on training split history
    print("Fitting causal asset-type baselines on training split history...")
    val_type_baselines = fit_asset_type_baselines(history_df, assets_df)

    # Compute training split features using ONLY training split history baselines
    print("Computing features for training split...")
    train_split_feat = compute_causal_features(
        history_df, assets_df, type_baselines=val_type_baselines
    )

    drop_feat_cols = ["row_id", "date", "fault_7d", "asset_obs_count", "cumulative_operating_hours", "history_depth_days"]
    feature_cols = [c for c in train_split_feat.columns if c not in drop_feat_cols]
    print(f"Number of causal features: {len(feature_cols)}")

    # Compute validation features causally with history_df prior to val_target_df
    print("Computing causal features for validation target...")
    val_combined, val_is_target = build_causal_history(history_df, val_target_df)
    val_features_all = compute_causal_features(
        val_combined, assets_df, type_baselines=val_type_baselines
    )
    val_feat = val_features_all[val_is_target].copy().reset_index(drop=True)
    val_labels = val_target_df.copy()

    X_train_val = train_split_feat[feature_cols]
    y_bin_train_val = (history_df["fault_7d"] != "healthy").astype(int)
    y_mult_train_val = history_df["fault_7d"].map(code_to_int).astype(int)

    X_val = val_feat[feature_cols]
    y_bin_val = (val_labels["fault_7d"] != "healthy").astype(int)
    y_mult_val = val_labels["fault_7d"].map(code_to_int).astype(int)

    pos_weight_val = (len(y_bin_train_val) - y_bin_train_val.sum()) / max(y_bin_train_val.sum(), 1)
    print(f"Validation split binary pos_weight: {pos_weight_val:.2f}")

    print("Fitting Stage 1 LightGBM Binary Model strictly on training split...")
    bin_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 1200,
        "learning_rate": 0.025,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model_bin_val = lgb.LGBMClassifier(**bin_params)
    model_bin_val.fit(
        X_train_val,
        y_bin_train_val,
        eval_set=[(X_val, y_bin_val)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    best_bin_trees = model_bin_val.best_iteration_ or 400
    print(f"Optimal binary n_estimators: {best_bin_trees}")

    class_counts_val = y_mult_train_val.value_counts().to_dict()
    total_val_samples = len(y_mult_train_val)
    n_classes = len(CODES)
    class_weights_val = {
        c_idx: total_val_samples / (n_classes * class_counts_val.get(c_idx, 1))
        for c_idx in range(n_classes)
    }
    sample_weights_val = y_mult_train_val.map(class_weights_val).to_numpy()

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

    print("Fitting Stage 1 LightGBM Multiclass Model strictly on training split...")
    model_mult_val = lgb.LGBMClassifier(**mult_params)
    model_mult_val.fit(
        X_train_val,
        y_mult_train_val,
        sample_weight=sample_weights_val,
        eval_set=[(X_val, y_mult_val)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    best_mult_trees = model_mult_val.best_iteration_ or 600
    print(f"Optimal multiclass n_estimators: {best_mult_trees}")

    # Generate genuine out-of-sample predictions on X_val
    val_risk = model_bin_val.predict_proba(X_val)[:, 1]
    val_mult_proba = model_mult_val.predict_proba(X_val)
    fault_proba = val_mult_proba[:, 1:]
    best_fault_idx = np.argmax(fault_proba, axis=1) + 1
    val_fault_codes_pred = pd.Series(best_fault_idx).map(int_to_code)

    # Decision threshold calibration across grid
    print("Calibrating decision threshold on validation set...")
    best_threshold = 0.40
    best_macro_f1 = -1.0
    y_bin_val_bool = (val_labels["fault_7d"] != "healthy")

    for th in np.linspace(0.05, 0.50, 46):
        th_fault_pred = val_fault_codes_pred.where(val_risk >= th, "healthy")
        f1_th = f1_score(
            val_labels.loc[y_bin_val_bool, "fault_7d"],
            th_fault_pred[y_bin_val_bool],
            labels=FAULT_CODES,
            average="macro",
            zero_division=0,
        )
        if f1_th > best_macro_f1:
            best_macro_f1 = f1_th
            best_threshold = float(round(th, 3))

    print(f"Optimal calibrated threshold: {best_threshold:.3f} (Validation Macro-F1: {best_macro_f1:.6f})")

    val_fault_type_pred = val_fault_codes_pred.where(val_risk >= best_threshold, "healthy")
    val_preds_df = pd.DataFrame({
        "row_id": val_labels["row_id"],
        "risk_7d": val_risk,
        "fault_type": val_fault_type_pred,
    })

    val_metrics = evaluate_predictions(
        val_labels,
        val_preds_df,
        seen_mask=pd.Series(split.val_seen_mask.values, index=val_labels.index),
    )

    print("\n=== Honest Out-of-Sample Validation Metrics ===")
    print(f"AP: {val_metrics['ap']:.6f} | Macro-F1: {val_metrics['macro_f1']:.6f}")
    if "seen_ap" in val_metrics:
        print(f"Seen Assets AP: {val_metrics['seen_ap']:.6f} | Seen Assets Macro-F1: {val_metrics['seen_macro_f1']:.6f}")
    if "unseen_ap" in val_metrics:
        print(f"Unseen Assets AP: {val_metrics['unseen_ap']:.6f} | Unseen Assets Macro-F1: {val_metrics['unseen_macro_f1']:.6f}")
    print("Per-class F1 (Overall):", val_metrics["per_class_f1"])

    # Unseen per-class F1 diagnostic
    unseen_mask = ~split.val_seen_mask.values
    unseen_faulty = unseen_mask & (val_labels["fault_7d"] != "healthy").values
    if unseen_faulty.sum() > 0:
        unseen_cls_f1 = f1_score(
            val_labels.loc[unseen_faulty, "fault_7d"],
            val_preds_df.loc[unseen_faulty, "fault_type"],
            labels=FAULT_CODES,
            average=None,
            zero_division=0,
        )
        print("Unseen Per-class F1:", {c: round(float(s), 4) for c, s in zip(FAULT_CODES, unseen_cls_f1)})
        print("Unseen true fault counts:", val_labels.loc[unseen_faulty, "fault_7d"].value_counts().to_dict())
        print("Unseen pred fault counts:", val_preds_df.loc[unseen_faulty, "fault_type"].value_counts().to_dict())

    # Feature importance diagnostic
    imp = pd.Series(model_bin_val.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop 15 Binary Model Features:", imp.head(15).to_dict())

    # =========================================================================
    # STAGE 2: Full Retraining & Test Inference
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 2: Full Retraining on All Training Data & Test Inference")
    print("=" * 70)

    # Compute full causal type baselines on entire train_df
    print("Fitting causal asset-type baselines on full training dataset...")
    full_type_baselines = fit_asset_type_baselines(train_df, assets_df)

    print("Computing full training features...")
    full_train_feat = compute_causal_features(
        train_df, assets_df, type_baselines=full_type_baselines
    )
    X_full = full_train_feat[feature_cols]
    y_bin_full = (train_df["fault_7d"] != "healthy").astype(int)
    y_mult_full = train_df["fault_7d"].map(code_to_int).astype(int)

    pos_weight_full = (len(y_bin_full) - y_bin_full.sum()) / max(y_bin_full.sum(), 1)

    bin_params_full = dict(bin_params)
    bin_params_full["n_estimators"] = int(round(best_bin_trees * 1.25))

    print(f"Retraining final Binary Model on full dataset ({len(X_full)} rows, {bin_params_full['n_estimators']} trees)...")
    model_bin = lgb.LGBMClassifier(**bin_params_full)
    model_bin.fit(X_full, y_bin_full)

    class_counts_full = y_mult_full.value_counts().to_dict()
    total_full_samples = len(y_mult_full)
    class_weights_full = {
        c_idx: total_full_samples / (n_classes * class_counts_full.get(c_idx, 1))
        for c_idx in range(n_classes)
    }
    sample_weights_full = y_mult_full.map(class_weights_full).to_numpy()

    mult_params_full = dict(mult_params)
    mult_params_full["n_estimators"] = int(round(best_mult_trees * 1.25))

    print(f"Retraining final Multiclass Model on full dataset ({len(X_full)} rows, {mult_params_full['n_estimators']} trees)...")
    model_mult = lgb.LGBMClassifier(**mult_params_full)
    model_mult.fit(X_full, y_mult_full, sample_weight=sample_weights_full)

    # Predict test.csv
    print("\nGenerating predictions for test.csv...")
    test_combined, test_is_target = build_causal_history(train_df, test_df)
    test_features_all = compute_causal_features(
        test_combined, assets_df, type_baselines=full_type_baselines
    )
    test_feat = test_features_all[test_is_target].copy().reset_index(drop=True)
    X_test = test_feat[feature_cols]

    test_risk = model_bin.predict_proba(X_test)[:, 1]
    test_mult_proba = model_mult.predict_proba(X_test)
    test_fault_proba = test_mult_proba[:, 1:]
    test_best_fault_idx = np.argmax(test_fault_proba, axis=1) + 1
    test_fault_codes_pred = pd.Series(test_best_fault_idx).map(int_to_code)

    test_fault_type_pred = test_fault_codes_pred.where(test_risk >= best_threshold, "healthy")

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

    # Save artifacts
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(model_bin, artifacts_dir / "model_bin.joblib")
    joblib.dump(model_mult, artifacts_dir / "model_mult.joblib")
    joblib.dump(feature_cols, artifacts_dir / "feature_cols.joblib")
    joblib.dump(full_type_baselines, artifacts_dir / "type_baselines.joblib")

    metrics_report = {
        "val_metrics": val_metrics,
        "threshold": best_threshold,
        "best_bin_trees": best_bin_trees,
        "best_mult_trees": best_mult_trees,
    }
    with open(artifacts_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    print("Models and artifacts saved successfully.")


if __name__ == "__main__":
    main()
