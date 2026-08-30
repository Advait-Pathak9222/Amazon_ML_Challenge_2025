import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except (ImportError, OSError) as exc:
    from sklearn.ensemble import HistGradientBoostingClassifier
    LGBMClassifier = None
    LGBM_AVAILABLE = False
    LGBM_IMPORT_ERROR = exc


def adversarial_validation(train_df, test_df, text_col="all_text_clean"):
    """
    Check if train and test come from the same distribution.

    The idea: train a classifier to tell train vs test apart.
    If AUC ~ 0.5, distributions are similar (good).
    If AUC >> 0.5, there's a domain shift (need to handle it).

    We saw ~0.56 AUC which means slight shift - handled by
    reweighting samples closer to test distribution.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import roc_auc_score

    # simple tfidf for the classifier
    tfidf = TfidfVectorizer(max_features=5000, sublinear_tf=True)
    train_feat = tfidf.fit_transform(train_df[text_col].fillna(""))
    test_feat = tfidf.transform(test_df[text_col].fillna(""))

    from scipy.sparse import vstack
    X = vstack([train_feat, test_feat])
    y = np.array([0] * len(train_df) + [1] * len(test_df))

    # 3-fold cv to get probabilities
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y))

    for train_idx, val_idx in kf.split(X):
        if LGBM_AVAILABLE:
            clf = LGBMClassifier(n_estimators=200, verbose=-1, random_state=42)
        else:
            print(
                "Warning: LightGBM classifier unavailable; using sklearn "
                f"fallback for adversarial validation. Original error: {LGBM_IMPORT_ERROR}"
            )
            clf = HistGradientBoostingClassifier(max_iter=100, random_state=42)
            X_train_part = X[train_idx].toarray()
            X_val_part = X[val_idx].toarray()
            clf.fit(X_train_part, y[train_idx])
            oof_probs[val_idx] = clf.predict_proba(X_val_part)[:, 1]
            continue
        clf.fit(X[train_idx], y[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

    auc = roc_auc_score(y, oof_probs)
    print(f"Adversarial validation AUC: {auc:.4f}")

    if auc > 0.55:
        print("  -> Some distribution shift detected")
        # return probabilities for train samples to use as weights
        train_probs = oof_probs[:len(train_df)]
        # samples that look more like test get higher weight
        weights = train_probs / (1 - train_probs + 1e-6)
        weights = np.clip(weights, 0.1, 10.0)
        return weights, auc
    else:
        print("  -> Distributions look similar, no reweighting needed")
        return np.ones(len(train_df)), auc


def compute_sample_weights(train_prices):
    """
    Give higher weight to samples in underrepresented price ranges.
    Prices have a long-tail distribution so cheap products dominate.
    """
    log_prices = np.log1p(train_prices)

    # bin into 20 buckets
    bins = pd.qcut(log_prices, q=20, duplicates="drop")
    bin_counts = bins.value_counts()

    # inverse frequency weighting
    weights = bins.map(lambda x: 1.0 / bin_counts.get(x, 1))
    weights = weights / weights.mean()  # normalize to mean=1

    return weights.values
