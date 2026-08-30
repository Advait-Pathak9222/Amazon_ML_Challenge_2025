"""
Main training script for the Amazon ML Challenge 2025.

Usage:
    python scripts/train.py --data_dir Data/ --output_dir experiments/

This runs the full pipeline:
1. Load and preprocess data
2. Extract text features (TF-IDF + SVD)
3. Extract tabular features (brand, quantity, pack size, etc.)
4. Train LightGBM with 5-fold CV
5. Optionally train XGBoost and cross-modal attention
6. Ensemble available model families and generate test predictions
"""

import argparse
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import load_data, prepare_dataframes, check_train_test_overlap
from src.features.text_features import build_features
from src.features.image_features import extract_image_features_batch
from src.models.cross_modal_attention import train_cross_modal_with_cv
from src.models.lgbm_model import create_tfidf_features, train_with_cv, train_xgb_with_cv
from src.models.ensemble import find_best_weights, weighted_ensemble
from src.training.adversarial_val import adversarial_validation


def to_builtin(value):
    """Convert NumPy values nested in metrics into JSON-friendly Python types."""
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main(args):
    print("=" * 60)
    print("Amazon ML Challenge 2025 - Price Prediction Pipeline")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/6] Loading data...")
    train, test = load_data(args.data_dir)
    if args.sample_rows:
        train = train.head(args.sample_rows).copy()
        test = test.head(args.sample_rows).copy()
        print(f"Using sample_rows={args.sample_rows} for a lightweight smoke run")

    # Step 2: Parse and preprocess
    print("\n[2/6] Preprocessing...")
    train, test = prepare_dataframes(train, test)
    overlap = check_train_test_overlap(train, test)

    # Step 3: Adversarial validation
    print("\n[3/6] Adversarial validation...")
    if args.use_adversarial_weights:
        adv_weights, adv_auc = adversarial_validation(train, test)
    else:
        adv_weights = np.ones(len(train))
        adv_auc = 0.5

    # Step 4: Feature extraction
    print("\n[4/6] Extracting features...")
    train, feature_maps = build_features(train, return_feature_maps=True)
    test = build_features(
        test,
        brand_counts=feature_maps["brand_counts"],
        unit_counts=feature_maps["unit_counts"],
    )

    # TF-IDF + SVD
    train_svd, test_svd, tfidf_artifacts = create_tfidf_features(
        train["all_text_clean"], test["all_text_clean"],
        n_components=args.svd_dims,
        return_artifacts=True,
    )

    # combine tabular + svd features
    tab_cols = ["quantity", "pack_size", "log_quantity", "log_pack",
                "word_count", "char_count", "digit_count", "upper_ratio",
                "has_premium_keyword", "log_brand_freq", "log_unit_freq",
                "is_count_unit", "is_volume_unit", "is_weight_unit",
                "parsed_value"]

    X_tab_train = train[tab_cols].fillna(0).values
    X_tab_test = test[tab_cols].fillna(0).values

    X_train = np.hstack([train_svd, X_tab_train])
    X_test = np.hstack([test_svd, X_tab_test])

    train_img = test_img = None
    needs_image_features = args.use_image_features or args.train_cross_modal
    if needs_image_features:
        print("  Extracting CLIP image features. This can be slow for the full dataset.")
        train_img = extract_image_features_batch(
            train["image_link"].tolist(),
            batch_size=args.image_batch_size,
            device=args.device,
        )
        test_img = extract_image_features_batch(
            test["image_link"].tolist(),
            batch_size=args.image_batch_size,
            device=args.device,
        )
    if args.use_image_features:
        X_train = np.hstack([X_train, train_img])
        X_test = np.hstack([X_test, test_img])

    y_train = train["price"].values
    cv_groups = train["catalog_content"].fillna("").values if args.grouped_cv else None

    print(f"  Feature matrix: {X_train.shape}")

    # Step 5: Train model
    print("\n[5/6] Training LightGBM (5-fold CV)...")
    lgbm_params = {
        "n_estimators": args.n_estimators,
        "learning_rate": args.lr,
        "max_depth": 8,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
    }

    models, oof_preds, fold_scores = train_with_cv(
        X_train, y_train, n_folds=args.n_folds, params=lgbm_params,
        sample_weights=adv_weights, groups=cv_groups,
    )

    model_sets = {"lgbm": models}
    oof_prediction_sets = {"lgbm": oof_preds}
    fold_score_sets = {"lgbm": fold_scores}
    test_prediction_sets = {
        "lgbm": np.mean([m.predict(X_test) for m in models], axis=0)
    }

    if args.train_xgb:
        print("\n[5b/6] Training XGBoost (5-fold CV)...")
        xgb_params = {
            "n_estimators": args.xgb_n_estimators,
            "learning_rate": args.xgb_lr,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "objective": "reg:squarederror",
            "tree_method": "hist",
        }
        xgb_models, xgb_oof, xgb_fold_scores = train_xgb_with_cv(
            X_train, y_train, n_folds=args.n_folds, params=xgb_params,
            sample_weights=adv_weights, groups=cv_groups,
        )
        model_sets["xgb"] = xgb_models
        oof_prediction_sets["xgb"] = xgb_oof
        fold_score_sets["xgb"] = xgb_fold_scores
        test_prediction_sets["xgb"] = np.mean([m.predict(X_test) for m in xgb_models], axis=0)

    if args.train_cross_modal:
        print("\n[5c/6] Training cross-modal attention network...")
        cross_packages, cross_oof, cross_test_preds, cross_fold_scores = train_cross_modal_with_cv(
            train_svd,
            train_img,
            X_tab_train.astype("float32"),
            y_train,
            test_svd,
            test_img,
            X_tab_test.astype("float32"),
            n_folds=args.n_folds,
            epochs=args.cross_modal_epochs,
            batch_size=args.cross_modal_batch_size,
            lr=args.cross_modal_lr,
            hidden=args.cross_modal_hidden,
            n_heads=args.cross_modal_heads,
            dropout=args.cross_modal_dropout,
            device=args.device,
            groups=cv_groups,
        )
        model_sets["cross_modal"] = cross_packages
        oof_prediction_sets["cross_modal"] = cross_oof
        fold_score_sets["cross_modal"] = cross_fold_scores
        test_prediction_sets["cross_modal"] = cross_test_preds

    # Step 6: Generate predictions
    print("\n[6/6] Generating test predictions...")
    model_order = list(test_prediction_sets)
    if len(model_order) > 1:
        ensemble_weights = find_best_weights(
            [oof_prediction_sets[name] for name in model_order],
            y_train,
            n_trials=args.ensemble_trials,
        )
        test_preds = weighted_ensemble(
            [test_prediction_sets[name] for name in model_order],
            ensemble_weights,
        )
        final_oof_preds = weighted_ensemble(
            [oof_prediction_sets[name] for name in model_order],
            ensemble_weights,
        )
    else:
        ensemble_weights = [1.0]
        test_preds = test_prediction_sets[model_order[0]]
        final_oof_preds = oof_prediction_sets[model_order[0]]
    test_preds = np.clip(test_preds, 0, None)

    # save output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True, parents=True)

    for model_name, trained_models in model_sets.items():
        if model_name == "cross_modal":
            with open(model_dir / "cross_modal_packages.pkl", "wb") as f:
                pickle.dump(trained_models, f)
            continue
        for i, model in enumerate(trained_models, start=1):
            with open(model_dir / f"{model_name}_fold_{i}.pkl", "wb") as f:
                pickle.dump(model, f)

    feature_artifacts = {
        "tfidf": tfidf_artifacts,
        "brand_counts": feature_maps["brand_counts"],
        "unit_counts": feature_maps["unit_counts"],
        "tab_cols": tab_cols,
        "svd_dims": args.svd_dims,
        "use_image_features": args.use_image_features,
        "train_cross_modal": args.train_cross_modal,
        "image_batch_size": args.image_batch_size,
        "device": args.device,
        "model_order": model_order,
        "ensemble_weights": ensemble_weights,
    }
    with open(model_dir / "feature_artifacts.pkl", "wb") as f:
        pickle.dump(feature_artifacts, f)

    submission = pd.DataFrame({
        "sample_id": test["sample_id"],
        "price": test_preds,
    })
    submission.to_csv(output_dir / "submission.csv", index=False)

    # save metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    results = {
        "cv_rmse": float(np.sqrt(mean_squared_error(y_train, final_oof_preds))),
        "cv_mae": float(mean_absolute_error(y_train, final_oof_preds)),
        "cv_r2": float(r2_score(y_train, final_oof_preds)),
        "adversarial_auc": float(adv_auc),
        "used_adversarial_weights": bool(args.use_adversarial_weights),
        "grouped_cv": bool(args.grouped_cv),
        "vocab_overlap": float(overlap),
        "n_features": int(X_train.shape[1]),
        "n_train": int(len(y_train)),
        "model_order": model_order,
        "ensemble_weights": [float(w) for w in ensemble_weights],
        "fold_scores": fold_score_sets,
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(to_builtin(results), f, indent=2)

    print(f"\nDone! Submission saved to {output_dir / 'submission.csv'}")
    print(f"Results saved to {output_dir / 'results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="Data/")
    parser.add_argument("--output_dir", default="experiments/")
    parser.add_argument("--svd_dims", type=int, default=128)
    parser.add_argument("--n_estimators", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--grouped_cv", action="store_true")
    parser.add_argument("--sample_rows", type=int, default=None)
    parser.add_argument("--use_image_features", action="store_true")
    parser.add_argument("--image_batch_size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train_xgb", action="store_true")
    parser.add_argument("--xgb_n_estimators", type=int, default=1200)
    parser.add_argument("--xgb_lr", type=float, default=0.03)
    parser.add_argument("--ensemble_trials", type=int, default=1000)
    parser.add_argument("--train_cross_modal", action="store_true")
    parser.add_argument("--cross_modal_epochs", type=int, default=5)
    parser.add_argument("--cross_modal_batch_size", type=int, default=128)
    parser.add_argument("--cross_modal_lr", type=float, default=0.001)
    parser.add_argument("--cross_modal_hidden", type=int, default=128)
    parser.add_argument("--cross_modal_heads", type=int, default=4)
    parser.add_argument("--cross_modal_dropout", type=float, default=0.1)
    parser.add_argument("--use_adversarial_weights", action="store_true", default=True)
    parser.add_argument("--no_adversarial_weights", dest="use_adversarial_weights", action="store_false")
    args = parser.parse_args()
    main(args)
