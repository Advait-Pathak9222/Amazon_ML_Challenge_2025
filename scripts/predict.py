"""
Generate predictions on test set using saved models.

Usage:
    python scripts/predict.py --data_dir Data/ --model_dir experiments/models/ --output submission.csv
"""

import argparse
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import load_data, prepare_dataframes
from src.features.text_features import build_features
from src.features.image_features import extract_image_features_batch
from src.models.cross_modal_attention import predict_cross_modal_packages
from src.models.ensemble import weighted_ensemble
from src.models.lgbm_model import transform_tfidf_features


def main(args):
    print("Loading test data...")
    train, test = load_data(args.data_dir)
    if args.sample_rows:
        train = train.head(args.sample_rows).copy()
        test = test.head(args.sample_rows).copy()
        print(f"Using sample_rows={args.sample_rows} for a lightweight smoke run")
    train, test = prepare_dataframes(train, test)

    model_dir = Path(args.model_dir)
    artifacts_path = model_dir / "feature_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"Missing {artifacts_path}. Run scripts/train.py first so prediction "
            "uses the same TF-IDF/SVD feature space as training."
        )
    with open(artifacts_path, "rb") as f:
        feature_artifacts = pickle.load(f)

    # features
    test = build_features(
        test,
        brand_counts=feature_artifacts["brand_counts"],
        unit_counts=feature_artifacts.get("unit_counts"),
    )

    test_svd = transform_tfidf_features(
        test["all_text_clean"], feature_artifacts["tfidf"]
    )

    tab_cols = feature_artifacts["tab_cols"]
    X_tab_test = test[tab_cols].fillna(0).values
    X_test = np.hstack([test_svd, X_tab_test])
    test_img = None
    needs_image_features = (
        feature_artifacts.get("use_image_features")
        or feature_artifacts.get("train_cross_modal")
    )
    if needs_image_features:
        print("Extracting CLIP image features for prediction...")
        test_img = extract_image_features_batch(
            test["image_link"].tolist(),
            batch_size=feature_artifacts.get("image_batch_size", 32),
            device=feature_artifacts.get("device", "cpu"),
        )
    if feature_artifacts.get("use_image_features"):
        X_test = np.hstack([X_test, test_img])

    # load models
    model_order = feature_artifacts.get("model_order", ["lgbm"])
    prediction_sets = []
    for model_name in model_order:
        if model_name == "cross_modal":
            package_path = model_dir / "cross_modal_packages.pkl"
            if not package_path.exists():
                raise FileNotFoundError(f"Missing {package_path}")
            with open(package_path, "rb") as f:
                packages = pickle.load(f)
            print(f"Loaded {len(packages)} cross_modal models")
            prediction_sets.append(
                predict_cross_modal_packages(
                    packages,
                    test_svd,
                    test_img,
                    X_tab_test.astype("float32"),
                    device=feature_artifacts.get("device", "cpu"),
                )
            )
            continue

        models = []
        for p in sorted(model_dir.glob(f"{model_name}_fold_*.pkl")):
            with open(p, "rb") as f:
                models.append(pickle.load(f))
        if not models:
            raise FileNotFoundError(f"No saved models found for family '{model_name}' in {model_dir}")
        print(f"Loaded {len(models)} {model_name} models")
        prediction_sets.append(np.mean([m.predict(X_test) for m in models], axis=0))

    # average or ensemble predictions
    weights = feature_artifacts.get("ensemble_weights", [1.0])
    preds = weighted_ensemble(prediction_sets, weights)
    preds = np.clip(preds, 0, None)

    # save
    out = pd.DataFrame({"sample_id": test["sample_id"], "price": preds})
    out.to_csv(args.output, index=False)
    print(f"Saved {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="Data/")
    parser.add_argument("--model_dir", default="experiments/models/")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--sample_rows", type=int, default=None)
    args = parser.parse_args()
    main(args)
