import re
import numpy as np
import pandas as pd


# regex patterns to pull out quantities from product text
QTY_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(fl\.?\s*oz|fluid\s*ounces?|ounces?|oz|ml|milliliters?|millilitres?|"
    r"liters?|litres?|l|mg|grams?|grammes?|g|kg|pounds?|lbs?|lb|count|ct)\b",
    re.I,
)
PACK_PATTERNS = [
    re.compile(r"\bpack\s*of\s*(\d{1,4})\b", re.I),
    re.compile(r"\b(\d{1,4})\s*[- ]?\s*pack\b", re.I),
    re.compile(r"\b(\d{1,4})\s*(?:pcs|pieces|count|ct)\b", re.I),
    re.compile(r"\b(\d{1,4})\s*x\b", re.I),
    re.compile(r"\bx\s*(\d{1,4})\b", re.I),
]
IPQ_PATTERN = re.compile(r"(?:IPQ|Item\s*Pack\s*Quantity)[:\s-]*(\d+(?:\.\d+)?)", re.I)

# for normalizing units to a common scale
UNIT_SCALE = {
    "ml": 1.0, "l": 1000.0,
    "milliliter": 1.0, "milliliters": 1.0,
    "millilitre": 1.0, "millilitres": 1.0,
    "fl oz": 29.5735, "fl. oz": 29.5735,
    "fluid ounce": 29.5735, "fluid ounces": 29.5735,
    "mg": 0.001, "g": 1.0, "kg": 1000.0,
    "gram": 1.0, "grams": 1.0, "gramme": 1.0, "grammes": 1.0,
    "ounce": 28.3495, "ounces": 28.3495, "oz": 28.3495,
    "pound": 453.592, "pounds": 453.592, "lb": 453.592, "lbs": 453.592,
    "liter": 1000.0, "liters": 1000.0, "litre": 1000.0, "litres": 1000.0,
    "count": 1.0, "ct": 1.0,
}

STOP_WORDS = {"pack", "of", "and", "for", "with", "the", "a", "an", "in", "to"}


def clean_text(text):
    """Remove html tags and extra whitespace"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_unit(unit):
    if not isinstance(unit, str):
        return "unknown"
    unit = unit.lower().strip()
    unit = re.sub(r"\s+", " ", unit)
    aliases = {
        "fl. oz": "fl oz",
        "fluid ounce": "fl oz",
        "fluid ounces": "fl oz",
        "ounces": "ounce",
        "oz": "ounce",
        "pounds": "pound",
        "lbs": "pound",
        "lb": "pound",
        "ct": "count",
        "pcs": "count",
        "piece": "count",
        "pieces": "count",
    }
    return aliases.get(unit, unit)


def extract_brand(text):
    """Pull the first meaningful word as brand name"""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-']+", text.lower())
    for t in tokens[:5]:
        if t not in STOP_WORDS and len(t) > 1:
            return t
    return "unknown"


def extract_quantity(text):
    """Find quantity + unit from text like '500ml' or '2 kg'"""
    matches = QTY_PATTERN.findall(text)
    if not matches:
        return 0.0

    # take the first match and normalize
    val, unit = float(matches[0][0]), normalize_unit(matches[0][1])
    scale = UNIT_SCALE.get(unit, 1.0)
    return val * scale


def normalize_quantity(value, unit):
    """Normalize parsed catalog Value/Unit to a comparable numeric scale."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    unit = normalize_unit(unit)
    return value * UNIT_SCALE.get(unit, 1.0)


def extract_pack_size(text):
    """Get pack size like 'pack of 6' or '3x'"""
    for pattern in PACK_PATTERNS:
        match = pattern.search(text)
        if match:
            return int(match.group(1))

    # also check IPQ field
    ipq = IPQ_PATTERN.search(text)
    if ipq:
        return int(float(ipq.group(1)))

    return 1


def get_text_stats(text):
    """Basic text statistics that correlate with price"""
    if not text:
        return {"word_count": 0, "char_count": 0, "digit_count": 0,
                "upper_ratio": 0.0, "has_premium_keyword": 0}

    words = text.split()
    digits = sum(c.isdigit() for c in text)
    uppers = sum(c.isupper() for c in text)

    # words that usually mean higher price
    premium_words = {"premium", "luxury", "professional", "organic",
                     "gold", "platinum", "pro", "advanced", "deluxe"}
    has_premium = int(any(w.lower() in premium_words for w in words))

    return {
        "word_count": len(words),
        "char_count": len(text),
        "digit_count": digits,
        "upper_ratio": uppers / max(len(text), 1),
        "has_premium_keyword": has_premium,
    }


def build_features(
    df,
    brand_counts=None,
    unit_counts=None,
    return_feature_maps=False,
    return_brand_counts=False,
):
    """
    Main function - takes a dataframe with 'catalog_content' column
    and returns it with new feature columns added.
    """
    print("Extracting text features...")

    df["clean_text"] = df["catalog_content"].apply(clean_text)
    if "parsed_unit" in df.columns:
        df["unit_norm"] = df["parsed_unit"].apply(normalize_unit)
    else:
        df["unit_norm"] = "unknown"
    brand_source = df["item_name"] if "item_name" in df.columns else df["clean_text"]
    df["brand"] = brand_source.fillna("").apply(extract_brand)
    df["quantity"] = df["clean_text"].apply(extract_quantity)
    if {"parsed_value", "parsed_unit"}.issubset(df.columns):
        parsed_qty = [
            normalize_quantity(value, unit)
            for value, unit in zip(df["parsed_value"], df["parsed_unit"])
        ]
        df["quantity"] = np.where(df["quantity"] > 0, df["quantity"], parsed_qty)
    df["pack_size"] = df["clean_text"].apply(extract_pack_size)
    df["pack_size"] = df["pack_size"].clip(lower=1, upper=1000)

    # log transform since quantities have a long tail
    df["log_quantity"] = np.log1p(df["quantity"])
    df["log_pack"] = np.log1p(df["pack_size"])

    # text stats
    stats = df["clean_text"].apply(get_text_stats).apply(pd.Series)
    df = pd.concat([df, stats], axis=1)

    # brand frequency - common brands might have different pricing
    if brand_counts is None:
        brand_counts = df["brand"].value_counts()
    df["brand_freq"] = df["brand"].map(brand_counts)
    df["brand_freq"] = df["brand_freq"].fillna(0)
    df["log_brand_freq"] = np.log1p(df["brand_freq"])

    if unit_counts is None:
        unit_counts = df["unit_norm"].value_counts()
    df["unit_freq"] = df["unit_norm"].map(unit_counts).fillna(0)
    df["log_unit_freq"] = np.log1p(df["unit_freq"])
    df["is_count_unit"] = df["unit_norm"].isin({"count", "each", "pack", "packs"}).astype(int)
    df["is_volume_unit"] = df["unit_norm"].isin(
        {"fl oz", "ml", "milliliter", "millilitre", "liter", "litre"}
    ).astype(int)
    df["is_weight_unit"] = df["unit_norm"].isin(
        {"ounce", "pound", "gram", "grams", "g", "kg"}
    ).astype(int)

    print(f"  -> {len(df.columns)} features total")
    if return_feature_maps:
        return df, {"brand_counts": brand_counts, "unit_counts": unit_counts}
    if return_brand_counts:
        return df, brand_counts
    return df
