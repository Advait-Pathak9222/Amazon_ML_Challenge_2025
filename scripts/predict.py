"""
Generate predictions on test set using saved models.

Usage:
    python scripts/predict.py --data_dir dataset/ --model_dir models/ --output submission.csv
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
from src.models.lgbm_model import create_tfidf_features


def main(args):
    print("Loading test data...")
    _, test = load_data(args.data_dir)
    train, _ = load_data(args.data_dir)  # need train for tfidf fit

    train, test = prepare_dataframes(train, test)

    # features
    train = build_features(train)
    test = build_features(test)

    train_svd, test_svd = create_tfidf_features(
        train["all_text_clean"], test["all_text_clean"],
    )

    tab_cols = ["quantity", "pack_size", "log_quantity", "log_pack",
                "word_count", "char_count", "digit_count", "upper_ratio",
                "has_premium_keyword", "log_brand_freq", "parsed_value"]

    X_test = np.hstack([test_svd, test[tab_cols].fillna(0).values])

    # load models
    model_dir = Path(args.model_dir)
    models = []
    for p in sorted(model_dir.glob("lgbm_fold_*.pkl")):
        with open(p, "rb") as f:
            models.append(pickle.load(f))
    print(f"Loaded {len(models)} models")

    # average predictions
    preds = np.mean([m.predict(X_test) for m in models], axis=0)
    preds = np.clip(preds, 0, None)

    # save
    out = pd.DataFrame({"sample_id": test["sample_id"], "price": preds})
    out.to_csv(args.output, index=False)
    print(f"Saved {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset/")
    parser.add_argument("--model_dir", default="models/")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()
    main(args)
