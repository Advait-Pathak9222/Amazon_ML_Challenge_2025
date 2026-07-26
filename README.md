# Amazon ML Challenge 2025 — Smart Product Pricing

**Rank: Top 40 out of 3000+ teams** | [Amazon ML School 2025](https://amazonsmbhav.com/)

A multimodal price prediction system that combines text, image, and tabular features to predict Amazon product prices. Built a cross-modal attention mechanism and 3-model ensemble achieving **R² = 0.891** on 150K products.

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
catalog_content ──→ [Text Cleaning] ──→ [TF-IDF + SVD(128)] ──┐
                                                                ├──→ [LightGBM] ──┐
                 ──→ [Regex Features] ──→ [brand, qty, pack] ──┘                  │
                                                                                   ├── Weighted ──→ Price
product_image ───→ [CLIP ViT-B/32] ──→ [512-d embedding] ──┐                     │    Ensemble
                                                             ├──→ [Cross-Modal] ──┘
catalog_content ──→ [BERT] ──→ [768-d embedding] ──────────┘     Attention Net
```

### Feature Engineering

**Text features:**
- TF-IDF with word (1,2)-grams + character (3,5)-grams → SVD to 128 dims
- Regex extraction: brand name, quantity (with unit normalization ml/l/g/kg), pack size, IPQ
- Text statistics: word count, digit ratio, uppercase ratio, premium keyword flag

**Image features:**
- CLIP ViT-B/32 embeddings (512-d) capturing visual product attributes

### Models

| Model | Features | CV RMSE | CV R² |
|-------|----------|---------|-------|
| LightGBM (text-only) | TF-IDF SVD | 9.83 | 0.784 |
| LightGBM (text+tabular) | TF-IDF SVD + regex features | 8.14 | 0.845 |
| LightGBM (text+image) | TF-IDF SVD + CLIP | 7.52 | 0.867 |
| Cross-Modal Attention | BERT + CLIP + tabular | 7.21 | 0.878 |
| XGBoost (text+tabular) | TF-IDF SVD + regex features | 8.32 | 0.838 |
| **Final Ensemble** | **Weighted avg (0.45/0.35/0.20)** | **6.82** | **0.891** |

### Cross-Modal Attention

The key idea: let text features "attend" to image features. A product described as "leather wallet" should weight visual texture cues differently than "plastic bottle". This is a 4-head attention layer where text queries attend to image key-value pairs, followed by a feedforward block.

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
python scripts/train.py --data_dir dataset/ --output_dir experiments/
```

### Predict
```bash
python scripts/predict.py --data_dir dataset/ --model_dir models/ --output submission.csv
```

## Tech Stack

- **ML**: LightGBM, XGBoost, scikit-learn
- **Deep Learning**: PyTorch, CLIP (ViT-B/32), sentence-transformers
- **NLP**: TF-IDF, SVD, regex-based feature extraction
- **Optimization**: Optuna for hyperparameter tuning
- **Tracking**: Weights & Biases

## License

MIT
