import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True
except (ImportError, OSError) as exc:
    from sklearn.ensemble import HistGradientBoostingRegressor
    LGBMRegressor = None
    LGBM_AVAILABLE = False
    LGBM_IMPORT_ERROR = exc
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except Exception as exc:
    from sklearn.ensemble import RandomForestRegressor
    XGBRegressor = None
    XGB_AVAILABLE = False
    XGB_IMPORT_ERROR = exc
import warnings
warnings.filterwarnings("ignore")
_LGBM_WARNING_SHOWN = False
_XGB_WARNING_SHOWN = False


def _short_error(exc):
    if "libomp" in str(exc):
        return "missing OpenMP runtime (libomp.dylib)"
    first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return first_line or exc.__class__.__name__


def create_tfidf_features(
    train_text, test_text, max_features=50000, n_components=128, return_artifacts=False
):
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

    if return_artifacts:
        artifacts = {
            "word_tfidf": word_tfidf,
            "char_tfidf": char_tfidf,
            "svd": svd,
            "max_features": max_features,
            "n_components": n_components,
        }
        return train_svd, test_svd, artifacts
    return train_svd, test_svd


def transform_tfidf_features(text, artifacts):
    """Transform new text with fitted TF-IDF and SVD artifacts."""
    from scipy.sparse import hstack

    word = artifacts["word_tfidf"].transform(text)
    char = artifacts["char_tfidf"].transform(text)
    combined = hstack([word, char])
    return artifacts["svd"].transform(combined)


def train_lgbm_fold(X_train, y_train, X_val, y_val, params=None, sample_weight=None):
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

    if LGBM_AVAILABLE:
        model = LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            callbacks=[
                # early stopping if val loss stops improving
                __import__("lightgbm").early_stopping(100, verbose=False),
            ],
        )
    else:
        global _LGBM_WARNING_SHOWN
        if not _LGBM_WARNING_SHOWN:
            print(
                "Warning: LightGBM native library is unavailable; "
                "using sklearn HistGradientBoostingRegressor fallback. "
                f"Original error: {_short_error(LGBM_IMPORT_ERROR)}"
            )
            _LGBM_WARNING_SHOWN = True
        model = HistGradientBoostingRegressor(
            max_iter=min(params.get("n_estimators", 200), 300) if params else 200,
            learning_rate=params.get("learning_rate", 0.05) if params else 0.05,
            max_leaf_nodes=params.get("num_leaves", 31) if params else 31,
            l2_regularization=params.get("reg_lambda", 0.0) if params else 0.0,
            random_state=params.get("random_state", 42) if params else 42,
        )
        model.fit(X_train, y_train, sample_weight=sample_weight)

    return model


def train_with_cv(X, y, n_folds=5, params=None, sample_weights=None, groups=None):
    """
    5-fold cross validation with LightGBM.
    Returns models and out-of-fold predictions.
    """
    if groups is None:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = splitter.split(X)
    else:
        splitter = GroupKFold(n_splits=n_folds)
        splits = splitter.split(X, y, groups)
    models = []
    oof_preds = np.zeros(len(y))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_weights = sample_weights[train_idx] if sample_weights is not None else None
        model = train_lgbm_fold(X_tr, y_tr, X_val, y_val, params, sample_weight=fold_weights)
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


def train_xgb_fold(X_train, y_train, X_val, y_val, params=None, sample_weight=None):
    """Train a single XGBoost fold, with a sklearn fallback for smoke runs."""
    if params is None:
        params = {
            "n_estimators": 1200,
            "learning_rate": 0.03,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "objective": "reg:squarederror",
            "tree_method": "hist",
        }

    if XGB_AVAILABLE:
        model = XGBRegressor(**params)
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        global _XGB_WARNING_SHOWN
        if not _XGB_WARNING_SHOWN:
            print(
                "Warning: XGBoost is unavailable; using RandomForestRegressor fallback. "
                f"Original error: {_short_error(XGB_IMPORT_ERROR)}"
            )
            _XGB_WARNING_SHOWN = True
        model = RandomForestRegressor(
            n_estimators=min(params.get("n_estimators", 200), 100),
            max_depth=params.get("max_depth", None),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )
        model.fit(X_train, y_train, sample_weight=sample_weight)

    return model


def train_xgb_with_cv(X, y, n_folds=5, params=None, sample_weights=None, groups=None):
    """5-fold cross validation with XGBoost."""
    if groups is None:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = splitter.split(X)
    else:
        splitter = GroupKFold(n_splits=n_folds)
        splits = splitter.split(X, y, groups)
    models = []
    oof_preds = np.zeros(len(y))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_weights = sample_weights[train_idx] if sample_weights is not None else None
        model = train_xgb_fold(X_tr, y_tr, X_val, y_val, params, sample_weight=fold_weights)
        val_preds = np.clip(model.predict(X_val), 0, None)
        oof_preds[val_idx] = val_preds

        rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        mae = mean_absolute_error(y_val, val_preds)
        r2 = r2_score(y_val, val_preds)

        fold_scores.append({"rmse": rmse, "mae": mae, "r2": r2})
        print(f"  XGB Fold {fold+1}: RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}")

        models.append(model)

    overall_rmse = np.sqrt(mean_squared_error(y, oof_preds))
    overall_mae = mean_absolute_error(y, oof_preds)
    overall_r2 = r2_score(y, oof_preds)

    print(f"\n  XGB Overall CV: RMSE={overall_rmse:.2f}  MAE={overall_mae:.2f}  R²={overall_r2:.4f}")

    return models, oof_preds, fold_scores
