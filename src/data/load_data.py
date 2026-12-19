
"""
load_data.py

Responsible for loading raw and processed vehicle datasets.
"""

import pandas as pd
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset directories
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


# Automobile dataset columns
AUTOMOBILE_COLUMNS = [
    "symboling", "normalized-losses", "make",
    "fuel-type", "aspiration", "num-of-doors",
    "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height",
    "curb-weight", "engine-type", "num-of-cylinders",
    "engine-size", "fuel-system", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm",
    "city-mpg", "highway-mpg", "price"
]


# Car Evaluation dataset columns
CAR_EVALUATION_COLUMNS = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]


# Auto MPG dataset columns
AUTO_MPG_COLUMNS = [
    "mpg", "cylinders", "displacement",
    "horsepower", "weight", "acceleration",
    "model_year", "origin", "car_name"
]


def load_automobile(raw=True):
    """
    Load the UCI Automobile dataset.

    raw=True  -> Load original dataset.
    raw=False -> Load cleaned CSV.
    """

    if raw:
        file_path = RAW_DATA_DIR / "automobile" / "imports-85.data"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(
            file_path,
            header=None,
            names=AUTOMOBILE_COLUMNS,
            na_values="?"
        )

    else:
        file_path = PROCESSED_DATA_DIR / "automobile_clean.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)

    return df


def load_car_evaluation(raw=True):
    """
    Load the UCI Car Evaluation dataset.
    """

    if raw:
        file_path = RAW_DATA_DIR / "car_evaluation" / "car.data"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(
            file_path,
            header=None,
            names=CAR_EVALUATION_COLUMNS
        )

    else:
        file_path = PROCESSED_DATA_DIR / "car_evaluation_clean.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)

    return df


def load_auto_mpg(raw=True):
    """
    Load the UCI Auto MPG dataset.
    """

    if raw:
        file_path = RAW_DATA_DIR / "auto_mpg" / "auto-mpg.data"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            names=AUTO_MPG_COLUMNS,
            na_values="?",
            quotechar='"'
        )

    else:
        file_path = PROCESSED_DATA_DIR / "auto_mpg_clean.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)

    return df


def load_all_datasets(raw=True):
    """
    Load all three vehicle datasets.

    Returns:
        Dictionary containing three DataFrames.
    """

    datasets = {
        "automobile": load_automobile(raw=raw),
        "car_evaluation": load_car_evaluation(raw=raw),
        "auto_mpg": load_auto_mpg(raw=raw)
    }

    return datasets


if __name__ == "__main__":

    datasets = load_all_datasets(raw=True)

    print("\n========== DATASET LOADING REPORT ==========")

    for name, df in datasets.items():

        print(f"\nDataset: {name}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(df.head(3))

    print("\nAll datasets loaded successfully!")
