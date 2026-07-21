import numpy as np
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.metrics import mean_squared_error, r2_score


def weighted_ensemble(predictions_list, weights=None):
    """
    Combine predictions from multiple models using weighted average.
    If weights not given, use equal weights.
    """
    n_models = len(predictions_list)
    if weights is None:
        weights = [1.0 / n_models] * n_models

    # normalize weights
    total = sum(weights)
    weights = [w / total for w in weights]

    result = np.zeros_like(predictions_list[0])
    for preds, w in zip(predictions_list, weights):
        result += w * preds

    return result


def find_best_weights(predictions_list, true_values, n_trials=1000):
    """
    Random search for the best ensemble weights.
    Simple but works well enough - tried Optuna but this was faster
    for just 3-4 models.
    """
    best_rmse = float("inf")
    best_weights = None
    n_models = len(predictions_list)

    rng = np.random.RandomState(42)

    for _ in range(n_trials):
        # random weights from dirichlet distribution
        weights = rng.dirichlet(np.ones(n_models))

        combined = weighted_ensemble(predictions_list, weights)
        rmse = np.sqrt(mean_squared_error(true_values, combined))

        if rmse < best_rmse:
            best_rmse = rmse
            best_weights = weights.tolist()

    print(f"Best ensemble weights: {[f'{w:.3f}' for w in best_weights]}")
    print(f"Best ensemble RMSE: {best_rmse:.2f}")

    return best_weights


def stacking_ensemble(oof_predictions, true_values, test_predictions):
    """
    Level-2 stacking: use out-of-fold predictions as features
    for a Ridge meta-learner.
    """
    # stack oof predictions as columns
    oof_stack = np.column_stack(oof_predictions)
    test_stack = np.column_stack(test_predictions)

    meta = Ridge(alpha=1.0)
    meta.fit(oof_stack, true_values)

    # predict on test
    meta_preds = meta.predict(test_stack)
    meta_preds = np.clip(meta_preds, 0, None)

    # oof score
    oof_meta = meta.predict(oof_stack)
    oof_rmse = np.sqrt(mean_squared_error(true_values, oof_meta))
    oof_r2 = r2_score(true_values, oof_meta)

    print(f"Stacking meta-learner: RMSE={oof_rmse:.2f}  R²={oof_r2:.4f}")

    return meta_preds, meta
