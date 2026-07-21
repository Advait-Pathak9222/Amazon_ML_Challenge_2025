"""
Main training script for the Amazon ML Challenge 2025.

Usage:
    python scripts/train.py --data_dir dataset/ --output_dir experiments/

This runs the full pipeline:
1. Load and preprocess data
2. Extract text features (TF-IDF + SVD)
3. Extract tabular features (brand, quantity, pack size, etc.)
4. Train LightGBM with 5-fold CV
5. (Optional) Train XGBoost and ensemble
6. Generate test predictions
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import load_data, prepare_dataframes, check_train_test_overlap
from src.features.text_features import build_features
from src.models.lgbm_model import create_tfidf_features, train_with_cv
from src.models.ensemble import find_best_weights, weighted_ensemble
from src.training.adversarial_val import adversarial_validation


def main(args):
    print("=" * 60)
    print("Amazon ML Challenge 2025 - Price Prediction Pipeline")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/6] Loading data...")
    train, test = load_data(args.data_dir)

    # Step 2: Parse and preprocess
    print("\n[2/6] Preprocessing...")
    train, test = prepare_dataframes(train, test)
    overlap = check_train_test_overlap(train, test)

    # Step 3: Adversarial validation
    print("\n[3/6] Adversarial validation...")
    adv_weights, adv_auc = adversarial_validation(train, test)

    # Step 4: Feature extraction
    print("\n[4/6] Extracting features...")
    train = build_features(train)
    test = build_features(test)

    # TF-IDF + SVD
    train_svd, test_svd = create_tfidf_features(
        train["all_text_clean"], test["all_text_clean"],
        n_components=args.svd_dims,
    )

    # combine tabular + svd features
    tab_cols = ["quantity", "pack_size", "log_quantity", "log_pack",
                "word_count", "char_count", "digit_count", "upper_ratio",
                "has_premium_keyword", "log_brand_freq", "parsed_value"]

    X_tab_train = train[tab_cols].fillna(0).values
    X_tab_test = test[tab_cols].fillna(0).values

    X_train = np.hstack([train_svd, X_tab_train])
    X_test = np.hstack([test_svd, X_tab_test])

    y_train = train["price"].values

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
        X_train, y_train, n_folds=5, params=lgbm_params,
    )

    # Step 6: Generate predictions
    print("\n[6/6] Generating test predictions...")
    test_preds_list = [m.predict(X_test) for m in models]
    test_preds = np.mean(test_preds_list, axis=0)
    test_preds = np.clip(test_preds, 0, None)

    # save output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    submission = pd.DataFrame({
        "sample_id": test["sample_id"],
        "price": test_preds,
    })
    submission.to_csv(output_dir / "submission.csv", index=False)

    # save metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    results = {
        "cv_rmse": float(np.sqrt(mean_squared_error(y_train, oof_preds))),
        "cv_mae": float(mean_absolute_error(y_train, oof_preds)),
        "cv_r2": float(r2_score(y_train, oof_preds)),
        "adversarial_auc": float(adv_auc),
        "vocab_overlap": float(overlap),
        "n_features": int(X_train.shape[1]),
        "n_train": int(len(y_train)),
        "fold_scores": fold_scores,
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone! Submission saved to {output_dir / 'submission.csv'}")
    print(f"Results saved to {output_dir / 'results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset/")
    parser.add_argument("--output_dir", default="experiments/")
    parser.add_argument("--svd_dims", type=int, default=128)
    parser.add_argument("--n_estimators", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()
    main(args)
