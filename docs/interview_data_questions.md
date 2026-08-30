# Interview Prep: Data Understanding And Likely Questions

## 1. Dataset Story

This is a supervised regression problem: each row is one Amazon product listing, and the target is `price`.

The attached files are:

- `Data/train.xlsx`: 75,000 rows, 4 columns: `sample_id`, `catalog_content`, `image_link`, `price`
- `Data/test.xlsx`: 75,000 rows, 3 columns: `sample_id`, `catalog_content`, `image_link`

There are no raw nulls in the required columns. That does not mean every semantic field is complete: `catalog_content` is a structured text blob, and some internal sections are absent.

Key internal coverage:

- Item name is present for about 99.99% of rows.
- Bullet points are present for about 81.0% of rows.
- Product description is present for about 43.4% of rows.
- `Value:` and `Unit:` labels are present for every row, but `Value` is nonzero for about 98.7%.
- All image links are non-null Amazon media URLs in the file; image missingness in the README should be explained as download/processing failures, not missing URL fields.

## 2. Target Distribution

The target is highly right-skewed:

- Mean price: 23.65
- Median price: 14.00
- Standard deviation: 33.38
- Minimum: 0.13
- Maximum: 2796.00
- Skewness: 13.60

Price bands:

| Band | Count | Share |
| --- | ---: | ---: |
| <= 5 | 13,142 | 17.52% |
| 5-10 | 15,622 | 20.83% |
| 10-20 | 19,158 | 25.54% |
| 20-50 | 18,986 | 25.31% |
| 50-100 | 6,199 | 8.27% |
| 100-500 | 1,876 | 2.50% |
| > 500 | 17 | 0.02% |

Interview explanation:

The distribution is dominated by inexpensive products, but a tiny number of very expensive products strongly affect RMSE. That is why I tracked both RMSE and MAE, clipped negative predictions, used log transforms on long-tailed numeric features, and considered sample weighting for rare price ranges. A log-price target would also be a reasonable alternative, but it changes the optimization objective: it improves relative error for cheap products and can under-penalize expensive outliers.

## 3. Text And Catalog Structure

The model gets most signal from `catalog_content`. It contains fields such as:

- `Item Name`
- `Bullet Point 1...N`
- `Product Description`
- `Value`
- `Unit`

Text richness itself is predictive:

- Spearman correlation between raw text length and price: about 0.258
- Spearman correlation between word count and price: about 0.254
- Products in the longest text-length quintile have median price about 22.99, versus about 9.99 in the shortest quintile.

Interpretation:

Longer listings often represent richer product bundles, premium listings, more complex products, or products with more attributes. This is not causal by itself, but it is useful signal for a predictive model.

## 4. Unit And Value Features

Most rows use a small number of units:

| Normalized unit | Share | Median price |
| --- | ---: | ---: |
| ounce | 58.70% | 12.99 |
| count | 24.36% | 18.49 |
| fl oz | 15.10% | 11.99 |
| none | 1.25% | 14.50 |
| pound | 0.32% | 25.21 |

`Value` is nonzero in about 98.7% of training rows. The relationship between size and price is real but noisy:

- Spearman correlation between parsed value and price: about 0.154
- Pearson correlation between log(value) and log(price): about 0.150

Why it is only moderate:

The same `Value` can mean different things depending on unit and category. For example, `12 ounce coffee`, `12 count cards`, and `12 fl oz sauce` have very different price dynamics. Unit-aware normalization is more defensible than using raw `Value` alone.

## 5. Duplicates And Leakage Risks

Checks found:

- Duplicate `sample_id`: 0 in train and test.
- Duplicate catalog rows in train: 100 duplicate occurrences; 193 affected rows when counting all members of duplicate groups.
- Duplicate image links in train: 2,712 duplicate occurrences; 4,887 affected rows when counting all members of duplicate groups.
- Train/test exact catalog overlap: 190 catalog strings.

Important nuance:

Some duplicate catalog groups have different prices. That can happen because identical catalog text may appear for different sellers, bundle states, availability periods, or noisy labels. Dropping duplicates blindly could lose valid price variation. For modeling, duplicates are both a signal opportunity and a validation risk; for cross-validation, group-aware splitting by exact catalog or image link would be a more conservative robustness check.

## 6. Train/Test Similarity

Simple non-model drift checks show train and test are very similar on parsed structure:

- Parsed value PSI: 0.0001
- Text length PSI: 0.0003
- Word count PSI: 0.0002
- Bullet count PSI: 0.0003
- Unit distribution total variation distance: 0.0029

The README reports adversarial validation AUC around 0.563. That means a classifier can distinguish train from test slightly better than random, but there is no severe split shift. My explanation should be:

An AUC near 0.5 would mean almost no detectable shift. An AUC of 0.563 suggests mild distribution shift, so I used adversarial probabilities as sample weights: train rows that look more test-like get higher importance. I would not overstate it as a major domain shift.

## 7. Likely Interview Questions And Strong Answers

### Q1. What is one row in your dataset?

One row is one product listing. The target is the listed product price. The input contains a structured catalog text field and an image URL. The important point is that `catalog_content` is not free text only; it embeds item name, bullet points, description, numeric value, and unit.

### Q2. Were there missing values?

There were no raw nulls in the main columns, but there was semantic missingness inside `catalog_content`: only about 43% of rows had product descriptions and about 81% had bullet points. For images, the file had non-null URLs, but some images can still fail during download or decoding, so the image pipeline uses zero embeddings/fallback behavior for failures.

### Q3. Why is the price distribution important?

Because it is heavily right-skewed. Most items are under 50 dollars, but a few expensive products dominate squared-error metrics. That affects metric choice, validation stability, and feature transforms. I used RMSE for competition alignment, MAE for robustness, and log transforms for long-tailed quantity and pack features.

### Q4. Why not just train on log(price)?

Log-price is a good alternative. It tends to optimize relative error and stabilize outliers. I would compare raw-price and log-price objectives using out-of-fold validation. For this challenge, if the leaderboard metric is RMSE on raw price, training directly on price can perform better for expensive items, while log-price may improve cheap-product relative accuracy.

### Q5. Why use both word-level and character-level TF-IDF?

Word n-grams capture semantic phrases like product types, flavors, materials, and brand-like tokens. Character n-grams are useful for messy catalog text: misspellings, compact units like `10.5oz`, brand variants, SKU-like fragments, and morphology. Combining them gives broader coverage than either one alone.

### Q6. Why reduce TF-IDF with SVD?

The raw TF-IDF matrix can be extremely high-dimensional and sparse. SVD compresses it into dense latent text factors, making it easier and faster for tree models to consume. It also reduces noise and collinearity among similar n-grams.

### Q7. Why use regex features when TF-IDF already sees the text?

TF-IDF can see tokens like `12`, `ounce`, and `pack`, but it does not understand unit normalization or arithmetic. Regex features explicitly extract price-relevant structured signals: quantity, pack size, unit/value, text length, digit density, premium keywords, and brand frequency. These features give the model direct numeric hooks.

### Q8. How did you handle units?

The right approach is to normalize common equivalent units: ounces/oz, fluid ounces/fl oz, pounds/lb, count/ct, grams/kg, ml/liters. Unit-aware value features matter because raw `Value` has different meaning across units and categories.

### Q9. What data quality issue did you find in your own code?

The first version extracted brand from raw `catalog_content`, so it picked up the literal label `Item Name` and returned `item` as the brand for all rows. The corrected version extracts brand from the parsed item name. That is a good example of why feature sanity checks matter.

### Q10. Why are duplicate catalogs dangerous?

If the exact same catalog appears in both train and validation folds, the validation score can be optimistic. Also, some duplicate catalogs have different prices, so exact text is not always a perfect key for price. A stricter validation strategy would use group splits by exact catalog or image link.

### Q11. What does adversarial validation tell you?

It trains a classifier to distinguish train rows from test rows. If AUC is 0.5, the split looks random. If it is high, the train/test distributions differ. Here AUC around 0.563 indicates mild shift, so I used test-likeness probabilities as sample weights rather than redesigning the whole validation approach.

### Q12. Could adversarial weighting hurt?

Yes. If the adversarial classifier learns noise or artifacts unrelated to the target, the weights can reduce effective sample size and overfit to the public test distribution. That is why it should be validated using out-of-fold metrics and clipped weights.

### Q13. Why is image data useful for price prediction?

Images can capture visual attributes that are missing or unreliable in text: packaging size, bundle count, material, premium appearance, color, and product type. CLIP embeddings are useful because they encode semantic visual information without training an image model from scratch.

### Q14. How do you handle failed image downloads?

Use a fixed zero vector or missing-image indicator/fallback image stats. The key is to keep feature dimensions stable and let the model learn that missing image information is a state rather than crashing the pipeline.

### Q15. Why cross-modal attention instead of concatenating text and image features?

Concatenation treats modalities independently until later layers. Cross-attention lets text condition which image dimensions matter. For example, visual texture matters for `leather wallet`, while packaging volume matters for `12 pack sauce`. That said, with one global text vector and one global image vector, cross-attention is relatively simple; a stronger version would attend over token-level text and image patch embeddings.

### Q16. What would you improve if you had more time?

I would compare random CV with group-aware CV, train a log-target variant, add calibrated unit-price features by category/unit, cache CLIP embeddings locally, add a missing-image indicator, and upgrade the cross-modal model from one dense text vector plus one dense image vector to token-level text and patch-level image attention.

### Q17. What is the biggest modeling risk?

Validation leakage through duplicate or near-duplicate catalog/image rows, and metric instability from the extreme price tail. Both can make CV look better than real generalization.

### Q18. What is the biggest data risk?

`catalog_content` is semi-structured and noisy. Labels like `Value` and `Unit` are strong, but they need normalization. Duplicate text with different prices also means the target is not fully determined by the provided features.

### Q19. How would you explain your result improvement?

Start from text-only TF-IDF/SVD as the baseline. Add tabular extraction to expose explicit quantity, pack, and listing-quality signals. Add image embeddings for visual attributes. Then ensemble models with different inductive biases so their errors are not perfectly correlated.

### Q20. If asked to run the code, what command should you use?

For a laptop-safe smoke run:

```bash
python3 scripts/train.py --data_dir Data --output_dir /tmp/amazon_ml_smoke --sample_rows 300 --svd_dims 16 --n_estimators 5 --n_folds 3 --no_adversarial_weights
python3 scripts/predict.py --data_dir Data --model_dir /tmp/amazon_ml_smoke/models --output /tmp/amazon_ml_smoke/prediction_check.csv --sample_rows 300
```

For the intended full LightGBM text+tabular run:

```bash
python3 scripts/train.py --data_dir Data --output_dir experiments
```

For optional image features, only run on a capable machine:

```bash
python3 scripts/train.py --data_dir Data --output_dir experiments --use_image_features
```

For the optional ensemble/cross-modal path, only run a small smoke version on this machine:

```bash
python3 scripts/train.py --data_dir Data --output_dir /tmp/amazon_ml_smoke_fullish --sample_rows 120 --svd_dims 16 --n_estimators 3 --n_folds 2 --no_adversarial_weights --train_xgb --xgb_n_estimators 3 --ensemble_trials 20 --train_cross_modal --cross_modal_epochs 1 --cross_modal_batch_size 64 --cross_modal_hidden 64
```
