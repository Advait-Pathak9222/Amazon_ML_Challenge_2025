import pandas as pd
import numpy as np
import re
from pathlib import Path


DATASET_FOLDER = Path("Data/")


def _read_table(path):
    """Read CSV or Excel files using the first sheet by default."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported data file type: {path}")


def _find_split_file(folder, split):
    for suffix in (".csv", ".xlsx", ".xls"):
        candidate = folder / f"{split}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {split}.csv, {split}.xlsx, or {split}.xls in {folder}"
    )


def load_data(data_dir=None):
    """Load train and test files from CSV or Excel."""
    folder = Path(data_dir) if data_dir else DATASET_FOLDER

    train_path = _find_split_file(folder, "train")
    test_path = _find_split_file(folder, "test")

    train = _read_table(train_path)
    test = _read_table(test_path)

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
