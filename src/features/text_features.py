import re
import numpy as np
import pandas as pd


# regex patterns to pull out quantities from product text
QTY_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|l|g|kg|mg|cm|mm|m)\b", re.I)
PACK_PATTERN = re.compile(r"(\d+)\s*(?:x|pack|pcs|pieces|count)\b", re.I)
IPQ_PATTERN = re.compile(r"(?:IPQ|Item\s*Pack\s*Quantity)[:\s-]*(\d+(?:\.\d+)?)", re.I)

# for normalizing units to a common scale
UNIT_SCALE = {
    "ml": 1.0, "l": 1000.0,
    "mg": 0.001, "g": 1.0, "kg": 1000.0,
    "cm": 1.0, "mm": 0.1, "m": 100.0,
}

STOP_WORDS = {"pack", "of", "and", "for", "with", "the", "a", "an", "in", "to"}


def clean_text(text):
    """Remove html tags and extra whitespace"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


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
    val, unit = float(matches[0][0]), matches[0][1].lower()
    scale = UNIT_SCALE.get(unit, 1.0)
    return val * scale


def extract_pack_size(text):
    """Get pack size like 'pack of 6' or '3x'"""
    match = PACK_PATTERN.search(text)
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


def build_features(df):
    """
    Main function - takes a dataframe with 'catalog_content' column
    and returns it with new feature columns added.
    """
    print("Extracting text features...")

    df["clean_text"] = df["catalog_content"].apply(clean_text)
    df["brand"] = df["clean_text"].apply(extract_brand)
    df["quantity"] = df["clean_text"].apply(extract_quantity)
    df["pack_size"] = df["clean_text"].apply(extract_pack_size)

    # log transform since quantities have a long tail
    df["log_quantity"] = np.log1p(df["quantity"])
    df["log_pack"] = np.log1p(df["pack_size"])

    # text stats
    stats = df["clean_text"].apply(get_text_stats).apply(pd.Series)
    df = pd.concat([df, stats], axis=1)

    # brand frequency - common brands might have different pricing
    brand_counts = df["brand"].value_counts()
    df["brand_freq"] = df["brand"].map(brand_counts)
    df["log_brand_freq"] = np.log1p(df["brand_freq"])

    print(f"  -> {len(df.columns)} features total")
    return df
