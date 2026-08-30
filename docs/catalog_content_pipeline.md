# Catalog Content Pipeline

## What `catalog_content` Looks Like

`catalog_content` is a semi-structured text blob, not just a plain product title. A typical row contains:

```text
Item Name: Salerno Cookies, The Original Butter Cookies, 8 Ounce (Pack of 4)
Bullet Point 1: Original Butter Cookies: Classic butter cookies made with real butter
Bullet Point 2: Variety Pack: Includes 4 boxes with 32 cookies total
Product Description: ...
Value: 32.0
Unit: Ounce
```

The pipeline treats this as three kinds of signal:

- Natural language signal: product name, bullets, description
- Structured numeric signal: value, unit, pack size, quantity
- Listing-quality signal: text length, digit count, uppercase ratio, premium keywords

## Step 1: Parse The Structured Sections

File: `src/data/preprocessing.py`

`parse_catalog_content()` scans each line and extracts:

- `item_name`
- `bullet_points`
- `description`
- `parsed_value`
- `parsed_unit`

Why:

The original column mixes labels and content. If we feed it directly everywhere, the model can waste capacity learning repeated labels such as `Item Name`, `Bullet Point`, `Value`, and `Unit`. Parsing gives cleaner text fields and exposes important numeric fields.

## Step 2: Build Clean Text For TF-IDF

The model combines:

```text
item_name + bullet_points + description
```

Then `preprocess_text()`:

- lowercases text
- removes punctuation
- collapses repeated whitespace

Why:

TF-IDF works best when equivalent tokens are normalized. Lowercasing makes `Organic` and `organic` the same token. Removing punctuation helps compact product text like `10.5oz`, commas, pipes, and brackets become easier to tokenize.

## Step 3: Extract Regex-Based Tabular Features

File: `src/features/text_features.py`

The project extracts:

- `brand`: first meaningful token from parsed item name
- `quantity`: detected from text or parsed `Value`/`Unit`
- `pack_size`: patterns such as `pack of 6`, `4 pack`, `32 count`, `3x`
- `log_quantity`
- `log_pack`
- `unit_norm`
- `log_unit_freq`
- `is_count_unit`
- `is_volume_unit`
- `is_weight_unit`
- `word_count`
- `char_count`
- `digit_count`
- `upper_ratio`
- `has_premium_keyword`
- `log_brand_freq`
- `parsed_value`

Why:

Text vectorizers can see tokens, but they do not understand that:

```text
12 oz = 12 ounce
1 lb = 16 ounces
pack of 6 = six units
```

Regex features give the model explicit numeric information about size, unit, and packaging.

## Step 4: Normalize Units

Unit spellings are normalized:

```text
oz / ounces / ounce       -> ounce
fl. oz / fluid ounces     -> fl oz
lb / lbs / pounds         -> pound
ct / count                -> count
```

Then quantity is converted when useful:

```text
1 ounce  -> 28.3495 grams
1 pound  -> 453.592 grams
1 fl oz  -> 29.5735 ml
1 liter  -> 1000 ml
```

Why:

Raw `Value` alone is ambiguous. `12 ounce`, `12 count`, and `12 fl oz` all have value `12`, but mean different things. Unit-aware features help the model compare product sizes more intelligently.

## Step 5: Use Log Transforms

The code creates:

```text
log_quantity = log1p(quantity)
log_pack = log1p(pack_size)
```

Why:

Quantities and pack sizes are long-tailed. A few products have very large values. Log transforms compress extreme values so they still provide signal without dominating the model.

Example:

```text
raw: 1, 10, 100, 1000
log: 0.69, 2.40, 4.62, 6.91
```

## Step 6: Word-Level TF-IDF

File: `src/models/lgbm_model.py`

The pipeline uses word TF-IDF with `(1, 2)` n-grams.

This captures:

- single words: `organic`, `coffee`, `leather`
- short phrases: `green tea`, `pack of`, `gluten free`

Why:

Product price depends heavily on product type, quality descriptors, flavor/material, and bundle language. Word n-grams capture these human-readable patterns.

## Step 7: Character-Level TF-IDF

The pipeline also uses character TF-IDF with `char_wb` n-grams from length 3 to 5.

This captures fragments like:

```text
oz
10oz
pack
glut
free
brand spellings
```

Why:

Catalog data is messy. Character n-grams are robust to:

- spelling variants
- compact unit strings
- brand variations
- punctuation differences
- product-code-like text

This is especially useful in e-commerce data.

## Step 8: SVD To Dense Text Embeddings

The word and character TF-IDF matrices are stacked, then reduced with TruncatedSVD to 128 dense dimensions by default.

Why:

Raw TF-IDF can have tens of thousands of sparse columns. Tree models can train on sparse features, but dense SVD features are smaller, faster, less noisy, and easier to combine with numeric features and neural modules.

The 128 size is a practical tradeoff:

- large enough to preserve broad text topics
- small enough for fast CV and ensembling
- compatible with dense models and attention blocks

It is not a magic number. It should be tuned as a validation hyperparameter. Reasonable alternatives are 64, 128, 256, or using the sparse TF-IDF matrix directly with linear models.

## Step 9: CLIP Image Embedding Size

CLIP ViT-B/32 produces a 512-dimensional image embedding.

Why 512?

That is the output dimension of the pretrained CLIP ViT-B/32 image encoder. We did not arbitrarily choose 512; it comes from the model architecture. Each product image becomes a 512-length vector representing visual semantics such as product type, packaging, material, and appearance.

## Step 10: Cross-Modal Attention

File: `src/models/cross_modal_attention.py`

The optional neural model takes:

- dense text embedding from TF-IDF/SVD
- 512-d CLIP image embedding
- tabular features

The text vector acts as the query. The image vector acts as key/value. The output is fused with tabular features and passed to a regression head.

Why:

Simple concatenation says:

```text
text features + image features -> model
```

Cross-attention says:

```text
given this text, which image information matters?
```

Example:

- For `leather wallet`, texture and material cues may matter.
- For `pack of 12 sauce bottles`, packaging count and size may matter.
- For `premium organic tea`, label/packaging cues may matter.

## Step 11: Final Training Matrix

Default lightweight path:

```text
X = [TF-IDF/SVD text features + regex/tabular catalog features]
```

Optional image path:

```text
X = [TF-IDF/SVD text features + regex/tabular features + CLIP image embedding]
```

Optional cross-modal path:

```text
text_svd + clip_image + tabular -> cross-modal neural regressor
```

## Interview Summary Answer

I treated `catalog_content` as semi-structured product metadata. First, I parsed item name, bullet points, description, value, and unit. Then I built a cleaned text field for TF-IDF and separately extracted numeric/catalog features such as quantity, unit, pack size, text length, premium keywords, and brand frequency. For text, I used both word and character TF-IDF because word n-grams capture semantic phrases while character n-grams handle messy e-commerce strings, units, and brand variants. I reduced the sparse TF-IDF space to 128 SVD dimensions to get compact dense text embeddings. These were combined with tabular features for LightGBM/XGBoost, and optionally with 512-dimensional CLIP image embeddings for multimodal and cross-attention models.

