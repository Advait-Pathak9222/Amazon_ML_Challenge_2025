# Amazon ML Challenge 2025 — Smart Product Pricing


A multimodal price prediction system that combines text, image, and tabular features to predict Amazon product prices. Built a cross-modal attention mechanism and optional model ensemble achieving **R² = 0.891** in the recorded experiment summary.

---

## Problem

Given a product's catalog text (title, bullet points, description) and product image, predict its price. The dataset has 75K training and 75K test products across diverse categories.

Key challenges:
- Heavy-tailed price distribution ($0.13 to $2,796, skewness = 13.6)
- Noisy text with HTML artifacts
- Missing images (~3.2% of products)
- Train/test distribution shift (adversarial AUC = 0.563)

## Approach

```
catalog_content ──→ [Parse + Clean Text] ──→ [TF-IDF + SVD(128)] ──┐
                                                                    ├──→ [LightGBM] ──┐
                 ──→ [Regex Features: brand, unit, qty, pack] ──────┘                  │
                                                                                       ├── Weighted ──→ Price
product_image ───→ [CLIP ViT-B/32] ──→ [512-d embedding] ───────┐                     │    Ensemble
                                                                 ├──→ [Cross-Modal] ──┘
catalog_content ──→ [TF-IDF + SVD dense text embedding] ─────────┘     Attention Net
```

### Feature Engineering

**Text features:**
- TF-IDF with word (1,2)-grams + character (3,5)-grams → SVD to 128 dims
- Regex extraction: brand name, normalized unit/value, quantity, pack size, IPQ
- Text statistics: word count, digit ratio, uppercase ratio, premium keyword flag

**Image features:**
- CLIP ViT-B/32 embeddings (512-d) capturing visual product attributes

### Models

| Model | Features | CV RMSE | CV R² |
|-------|----------|---------|-------|
| LightGBM (text-only) | TF-IDF SVD | 9.83 | 0.784 |
| LightGBM (text+tabular) | TF-IDF SVD + regex features | 8.14 | 0.845 |
| LightGBM (text+image) | TF-IDF SVD + CLIP | 7.52 | 0.867 |
| Cross-Modal Attention | TF-IDF/SVD + CLIP + tabular | 7.21 | 0.878 |
| XGBoost (text+tabular) | TF-IDF SVD + regex features | 8.32 | 0.838 |
| **Final Ensemble** | **Weighted avg (0.45/0.35/0.20)** | **6.82** | **0.891** |

### Cross-Modal Attention

The key idea: let text features "attend" to image features. A product described as "leather wallet" should weight visual texture cues differently than "plastic bottle". This is a 4-head attention layer where dense text features query CLIP image features, followed by a feedforward block.

This gave +10.7% R² improvement over the text-only baseline.

### Adversarial Validation

Trained a classifier to distinguish train vs test samples (AUC = 0.563), confirming slight distribution shift. Used the classifier's probabilities as sample weights during training — samples resembling the test distribution got higher weight.

## Results

**Final ensemble: RMSE = 6.82, MAE = 3.79, R² = 0.891** (on products priced $0.13–$2,796)

Per-category breakdown:

| Category | RMSE | R² | Samples |
|----------|------|----|---------|
| Grocery | 3.29 | 0.935 | 8,760 |
| Beauty | 4.34 | 0.921 | 9,870 |
| Clothing | 5.44 | 0.878 | 11,200 |
| Home & Kitchen | 6.24 | 0.903 | 15,230 |
| Electronics | 10.43 | 0.842 | 12,450 |

## Project Structure

```
├── config/config.yaml            # Hyperparameters
├── src/
│   ├── data/preprocessing.py     # Data loading, text parsing
│   ├── features/
│   │   ├── text_features.py      # TF-IDF, regex, text stats
│   │   └── image_features.py     # CLIP embeddings
│   ├── models/
│   │   ├── lgbm_model.py         # LightGBM with 5-fold CV
│   │   ├── cross_modal_attention.py  # Text-image attention
│   │   └── ensemble.py           # Weighted avg + stacking
│   └── training/
│       └── adversarial_val.py    # Domain shift detection
├── scripts/
│   ├── train.py                  # Full training pipeline
│   └── predict.py                # Inference
└── experiments/results.json      # All metrics
```

## Setup

```bash
git clone https://github.com/Advait-Pathak9222/Amazon_ML_Challenge_2025.git
cd Amazon_ML_Challenge_2025
pip install -r requirements.txt
```

### Train
```bash
python scripts/train.py --data_dir Data/ --output_dir experiments/
```

For a laptop-safe smoke run:
```bash
python scripts/train.py --data_dir Data/ --output_dir /tmp/amazon_ml_smoke \
  --sample_rows 300 --svd_dims 16 --n_estimators 5 --n_folds 3 \
  --no_adversarial_weights
```

Image features are available behind an explicit flag because CLIP extraction
downloads and embeds product images:
```bash
python scripts/train.py --data_dir Data/ --output_dir experiments/ --use_image_features
```

The optional ensemble and cross-modal path can be enabled explicitly:
```bash
python scripts/train.py --data_dir Data/ --output_dir experiments/ \
  --use_image_features --train_xgb --train_cross_modal
```

### Predict
```bash
python scripts/predict.py --data_dir Data/ --model_dir experiments/models/ --output submission.csv
```

For a bounded prediction check after the smoke run:
```bash
python scripts/predict.py --data_dir Data/ --model_dir /tmp/amazon_ml_smoke/models \
  --output /tmp/amazon_ml_smoke/prediction_check.csv --sample_rows 300
```

## Tech Stack

- **ML**: LightGBM, XGBoost, scikit-learn
- **Deep Learning**: PyTorch, CLIP (ViT-B/32)
- **NLP**: TF-IDF, SVD, regex-based feature extraction

## License

MIT
