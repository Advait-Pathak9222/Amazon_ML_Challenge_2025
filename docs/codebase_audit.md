# Codebase Audit

## Is The Codebase Apt For The Objective?

Yes, after the patching pass, the codebase is now suitable for the interview objective:

- It runs on the checked-in `Data/train.xlsx` and `Data/test.xlsx`.
- It has a laptop-safe default path: TF-IDF/SVD + catalog tabular features + LightGBM.
- It has optional switches for heavier parts: CLIP image embeddings, XGBoost, cross-modal attention, and ensembling.
- It saves reusable training artifacts so prediction uses the exact same feature space.
- It stays small and readable: no extra framework, no large new directory structure, and no hidden notebook-only logic.

## What Was Missing Or Weak Before

1. The code expected `dataset/train.csv`, but the repo contains `Data/train.xlsx`.
2. Prediction refit TF-IDF/SVD instead of loading the training-time vectorizers, which could create inconsistent features.
3. Adversarial validation weights were computed but not passed into model training.
4. Brand extraction used raw `catalog_content`, so it learned the label `Item Name` instead of real brands.
5. Unit handling missed most real dataset units such as `ounce`, `fl oz`, and `count`.
6. Pack-size regex could produce extreme false positives.
7. README mentioned ensemble and cross-modal attention, but the main script did not expose runnable switches for them.
8. LightGBM/XGBoost could fail on macOS if `libomp.dylib` was missing.

## What Is Fixed Now

1. `load_data()` reads CSV or Excel automatically.
2. Default paths now point to `Data/`.
3. `train.py` saves:
   - fold models
   - fitted word TF-IDF
   - fitted character TF-IDF
   - fitted SVD
   - brand frequency map
   - unit frequency map
   - tabular column list
   - model order
   - ensemble weights
4. `predict.py` loads these artifacts and reuses the same feature transformations.
5. Brand is extracted from parsed item name.
6. Units are normalized and compact unit flags are added.
7. `--grouped_cv` is available to reduce duplicate-catalog leakage in validation.
8. `--train_xgb` enables optional XGBoost CV.
9. `--train_cross_modal` enables optional cross-modal attention training.
10. `--use_image_features` adds CLIP image embeddings to tree models.
11. If CLIP is unavailable, image features become stable zero vectors instead of crashing.
12. If LightGBM/XGBoost native libraries fail, smoke runs fall back to scikit-learn models with a clear warning.

## What Remains Intentionally Lightweight

The cross-modal model uses dense TF-IDF/SVD text vectors and 512-dimensional CLIP image embeddings. It does not use full BERT token embeddings or CLIP patch-level attention. That is intentional for readability and laptop safety.

The honest interview framing is:

> The repository provides a runnable, compact implementation of the competition pipeline. The default path is text/tabular gradient boosting. Optional flags enable image features, XGBoost, cross-modal attention, and ensemble search. A more research-heavy version could replace dense text/image vectors with token-level and patch-level attention, but that would make the code much heavier.

## Commands Verified

Default smoke train:

```bash
python3 scripts/train.py --data_dir Data --output_dir /tmp/amazon_ml_smoke_basic --sample_rows 250 --svd_dims 16 --n_estimators 5 --n_folds 3 --no_adversarial_weights --grouped_cv
```

Optional ensemble/cross-modal smoke train:

```bash
python3 scripts/train.py --data_dir Data --output_dir /tmp/amazon_ml_smoke_tiny --sample_rows 60 --svd_dims 8 --n_estimators 2 --n_folds 2 --no_adversarial_weights --train_xgb --xgb_n_estimators 2 --ensemble_trials 5 --train_cross_modal --cross_modal_epochs 1 --cross_modal_batch_size 32 --cross_modal_hidden 32
```

Prediction from optional smoke artifacts:

```bash
python3 scripts/predict.py --data_dir Data --model_dir /tmp/amazon_ml_smoke_tiny/models --output /tmp/amazon_ml_smoke_tiny/prediction_check.csv --sample_rows 60
```

