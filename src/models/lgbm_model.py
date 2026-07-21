import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings("ignore")


def create_tfidf_features(train_text, test_text, max_features=50000, n_components=128):
    """
    TF-IDF with both word and character n-grams,
    then SVD to reduce dimensionality.
    """
    # word-level tfidf
    word_tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    train_word = word_tfidf.fit_transform(train_text)
    test_word = word_tfidf.transform(test_text)

    # char-level tfidf - catches brand names and units better
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        max_features=max_features,
        ngram_range=(3, 5),
        sublinear_tf=True,
    )
    train_char = char_tfidf.fit_transform(train_text)
    test_char = char_tfidf.transform(test_text)

    # stack them
    from scipy.sparse import hstack
    train_combined = hstack([train_word, train_char])
    test_combined = hstack([test_word, test_char])

    # SVD to get dense features
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    train_svd = svd.fit_transform(train_combined)
    test_svd = svd.transform(test_combined)

    explained = svd.explained_variance_ratio_.sum()
    print(f"  SVD: {n_components} components explain {explained:.1%} of variance")

    return train_svd, test_svd


def train_lgbm_fold(X_train, y_train, X_val, y_val, params=None):
    """Train a single LightGBM model on one fold"""
    if params is None:
        params = {
            "n_estimators": 2000,
            "learning_rate": 0.05,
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

    model = LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            # early stopping if val loss stops improving
            __import__("lightgbm").early_stopping(100, verbose=False),
        ],
    )

    return model


def train_with_cv(X, y, n_folds=5, params=None):
    """
    5-fold cross validation with LightGBM.
    Returns models and out-of-fold predictions.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    models = []
    oof_preds = np.zeros(len(y))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = train_lgbm_fold(X_tr, y_tr, X_val, y_val, params)
        val_preds = model.predict(X_val)

        # clip negative prices
        val_preds = np.clip(val_preds, 0, None)
        oof_preds[val_idx] = val_preds

        rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        mae = mean_absolute_error(y_val, val_preds)
        r2 = r2_score(y_val, val_preds)

        fold_scores.append({"rmse": rmse, "mae": mae, "r2": r2})
        print(f"  Fold {fold+1}: RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}")

        models.append(model)

    # overall metrics
    overall_rmse = np.sqrt(mean_squared_error(y, oof_preds))
    overall_mae = mean_absolute_error(y, oof_preds)
    overall_r2 = r2_score(y, oof_preds)

    print(f"\n  Overall CV: RMSE={overall_rmse:.2f}  MAE={overall_mae:.2f}  R²={overall_r2:.4f}")

    return models, oof_preds, fold_scores
