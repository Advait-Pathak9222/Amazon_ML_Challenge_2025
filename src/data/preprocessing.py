import pandas as pd
import numpy as np
import re
from pathlib import Path


DATASET_FOLDER = Path("dataset/")


def load_data(data_dir=None):
    """Load train and test CSVs"""
    folder = Path(data_dir) if data_dir else DATASET_FOLDER

    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")

    print(f"Train: {train.shape[0]} rows, {train.shape[1]} cols")
    print(f"Test:  {test.shape[0]} rows, {test.shape[1]} cols")

    return train, test


def parse_catalog_content(content):
    """
    Parse the catalog_content field which has a specific format:
    Item Name: ...
    Bullet Point 1: ...
    Product Description: ...
    Value: ...
    Unit: ...
    """
    result = {
        "item_name": "",
        "bullet_points": "",
        "description": "",
        "value": 0.0,
        "unit": "unknown",
    }

    if pd.isna(content):
        return result

    for line in content.split("\n"):
        line = line.strip()
        if line.startswith("Item Name:"):
            result["item_name"] = line.split(":", 1)[1].strip()
        elif line.startswith("Bullet Point"):
            bp = line.split(":", 1)[1].strip() if ":" in line else ""
            result["bullet_points"] += " " + bp
        elif line.startswith("Product Description:"):
            result["description"] = line.split(":", 1)[1].strip()
        elif line.startswith("Value:"):
            try:
                result["value"] = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("Unit:"):
            result["unit"] = line.split(":", 1)[1].strip().lower()

    return result


def preprocess_text(text):
    """Lowercase, remove punctuation, collapse whitespace"""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_dataframes(train, test):
    """Parse catalog content and create clean text columns"""
    print("Parsing catalog content...")

    for df in [train, test]:
        parsed = df["catalog_content"].apply(parse_catalog_content).apply(pd.Series)
        df["item_name"] = parsed["item_name"]
        df["bullet_points"] = parsed["bullet_points"]
        df["description"] = parsed["description"]
        df["parsed_value"] = parsed["value"]
        df["parsed_unit"] = parsed["unit"]

        # combine all text for tfidf
        df["all_text"] = (
            df["item_name"].fillna("") + " " +
            df["bullet_points"].fillna("") + " " +
            df["description"].fillna("")
        )
        df["all_text_clean"] = df["all_text"].apply(preprocess_text)

    print("Done.")
    return train, test


def check_train_test_overlap(train, test):
    """
    Quick check for distribution shift between train and test.
    Useful for adversarial validation later.
    """
    train_words = set(" ".join(train["all_text_clean"].head(1000)).split())
    test_words = set(" ".join(test["all_text_clean"].head(1000)).split())

    overlap = len(train_words & test_words)
    total = len(train_words | test_words)
    ratio = overlap / max(total, 1)

    print(f"Vocabulary overlap (sample): {ratio:.1%}")
    print(f"  Train unique words: {len(train_words)}")
    print(f"  Test unique words:  {len(test_words)}")
    print(f"  Shared words:       {overlap}")

    return ratio
