
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.1: RECOMMENDATION DATASET PREPARATION

Source:
    data/processed/automobile_clean.csv

Outputs:
    data/processed/recommendations/automobile_recommendation_catalog.csv
    reports/recommendations/module_6_1_summary.json

Important:
    - Original cleaned dataset is never modified.
    - Vehicles without prices are excluded.
    - Missing optional attributes are preserved.
    - Price currency is not assumed.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "automobile_clean.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "recommendations"
)

CATALOG_FILE = OUTPUT_DIR / "automobile_recommendation_catalog.csv"
SUMMARY_FILE = REPORT_DIR / "module_6_1_summary.json"


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "make",
    "fuel-type",
    "aspiration",
    "num-of-doors",
    "body-style",
    "drive-wheels",
    "engine-location",
    "wheel-base",
    "length",
    "width",
    "height",
    "curb-weight",
    "engine-type",
    "num-of-cylinders",
    "engine-size",
    "fuel-system",
    "bore",
    "stroke",
    "compression-ratio",
    "horsepower",
    "peak-rpm",
    "city-mpg",
    "highway-mpg",
    "price",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():
    """Load and validate the existing cleaned automobile dataset."""

    logger.info("Loading automobile dataset...")

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE_FILE}"
        )

    df = pd.read_csv(SOURCE_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    logger.info("Original records: %d", len(df))
    logger.info("Original columns: %d", len(df.columns))

    return df


# ============================================================
# CLEAN RECOMMENDATION DATA
# ============================================================

def prepare_catalog(df):
    """
    Prepare a separate recommendation catalogue.

    Does not modify the original dataset.
    """

    logger.info("Preparing recommendation catalogue...")

    original_count = len(df)

    catalog = df.copy()

    # --------------------------------------------------------
    # 1. Remove records without valid prices
    # --------------------------------------------------------

    catalog["price"] = pd.to_numeric(
        catalog["price"],
        errors="coerce"
    )

    catalog = catalog.dropna(
        subset=["price"]
    ).copy()

    catalog = catalog[
        catalog["price"] > 0
    ].copy()

    removed_count = original_count - len(catalog)

    logger.info(
        "Records excluded due to missing/invalid prices: %d",
        removed_count
    )

    # --------------------------------------------------------
    # 2. Standardize categorical values
    # --------------------------------------------------------

    categorical_columns = catalog.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in categorical_columns:
        catalog[column] = (
            catalog[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        catalog[column] = catalog[column].replace(
            {"": pd.NA, "?": pd.NA}
        )

    # --------------------------------------------------------
    # 3. Convert numerical attributes safely
    # --------------------------------------------------------

    numerical_columns = [
        "normalized-losses",
        "wheel-base",
        "length",
        "width",
        "height",
        "curb-weight",
        "engine-size",
        "bore",
        "stroke",
        "compression-ratio",
        "horsepower",
        "peak-rpm",
        "city-mpg",
        "highway-mpg",
        "price",
    ]

    for column in numerical_columns:
        if column in catalog.columns:
            catalog[column] = pd.to_numeric(
                catalog[column],
                errors="coerce"
            )

    # --------------------------------------------------------
    # 4. Generate stable catalogue IDs
    # --------------------------------------------------------

    catalog = catalog.reset_index(drop=True)

    catalog.insert(
        0,
        "vehicle_id",
        [
            f"AUTO_{index:04d}"
            for index in range(1, len(catalog) + 1)
        ]
    )

    # --------------------------------------------------------
    # 5. Create readable vehicle names
    # --------------------------------------------------------

    catalog["vehicle_name"] = (
        catalog["make"].fillna("unknown").str.title()
        + " "
        + catalog["body-style"].fillna("vehicle").str.title()
        + " "
        + catalog["engine-size"].fillna(0).astype(int).astype(str)
        + "cc"
    )

    # --------------------------------------------------------
    # 6. Feature engineering
    # --------------------------------------------------------

    # Power-to-weight ratio
    catalog["power_to_weight_ratio"] = np.where(
        (
            catalog["horsepower"].notna()
            & catalog["curb-weight"].notna()
            & (catalog["curb-weight"] > 0)
        ),
        catalog["horsepower"] / catalog["curb-weight"],
        np.nan
    )

    # Average mileage in the dataset's MPG units
    catalog["average_mpg"] = catalog[
        ["city-mpg", "highway-mpg"]
    ].mean(axis=1)

    # Difference between highway and city mileage
    catalog["highway_mpg_advantage"] = (
        catalog["highway-mpg"] - catalog["city-mpg"]
    )

    # Engine size category
    catalog["engine_size_category"] = pd.cut(
        catalog["engine-size"],
        bins=[0, 100, 150, 200, float("inf")],
        labels=[
            "small",
            "medium",
            "large",
            "very_large"
        ],
        include_lowest=True
    ).astype("string")

    # --------------------------------------------------------
    # 7. Preserve price without assuming currency
    # --------------------------------------------------------

    catalog = catalog.rename(
        columns={"price": "dataset_price"}
    )

    # --------------------------------------------------------
    # 8. Ensure unique vehicle IDs
    # --------------------------------------------------------

    if catalog["vehicle_id"].duplicated().any():
        raise ValueError("Duplicate vehicle IDs detected.")

    # --------------------------------------------------------
    # 9. Final validation
    # --------------------------------------------------------

    if catalog.empty:
        raise ValueError(
            "Recommendation catalogue is empty."
        )

    if catalog["dataset_price"].isna().any():
        raise ValueError(
            "Missing prices remain in the recommendation catalogue."
        )

    if (catalog["dataset_price"] <= 0).any():
        raise ValueError(
            "Invalid prices remain in the recommendation catalogue."
        )

    logger.info(
        "Recommendation catalogue records: %d",
        len(catalog)
    )

    return catalog, removed_count


# ============================================================
# GENERATE SUMMARY
# ============================================================

def generate_summary(source_df, catalog, removed_count):
    """Generate a JSON summary of the preparation process."""

    summary = {
        "module": "6.1",
        "module_name": "Recommendation Dataset Preparation",
        "source_dataset": "automobile_clean.csv",
        "source_records": int(len(source_df)),
        "recommendation_records": int(len(catalog)),
        "excluded_records": int(removed_count),
        "recommendation_features": int(
            len(catalog.columns)
        ),
        "unique_manufacturers": int(
            catalog["make"].nunique()
        ),
        "unique_body_styles": int(
            catalog["body-style"].nunique()
        ),
        "unique_fuel_types": int(
            catalog["fuel-type"].nunique()
        ),
        "price_information": {
            "column": "dataset_price",
            "minimum": float(
                catalog["dataset_price"].min()
            ),
            "maximum": float(
                catalog["dataset_price"].max()
            ),
            "currency": "Unverified - original dataset units preserved"
        },
        "missing_values": {
            column: int(count)
            for column, count in catalog.isnull().sum().items()
            if count > 0
        },
        "engineered_features": [
            "power_to_weight_ratio",
            "average_mpg",
            "highway_mpg_advantage",
            "engine_size_category"
        ],
        "validation": {
            "vehicle_ids_unique": bool(
                catalog["vehicle_id"].is_unique
            ),
            "all_prices_valid": bool(
                catalog["dataset_price"].notna().all()
                and (catalog["dataset_price"] > 0).all()
            ),
            "duplicate_rows": int(
                catalog.duplicated().sum()
            )
        }
    }

    return summary


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(catalog, summary):
    """Save the catalogue and preparation report."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    catalog.to_csv(
        CATALOG_FILE,
        index=False
    )

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("Catalogue saved: %s", CATALOG_FILE)
    logger.info("Summary saved: %s", SUMMARY_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.1: RECOMMENDATION DATASET PREPARATION")
    print("=" * 65)

    source_df = load_dataset()

    catalog, removed_count = prepare_catalog(
        source_df
    )

    summary = generate_summary(
        source_df,
        catalog,
        removed_count
    )

    save_outputs(
        catalog,
        summary
    )

    print("\n" + "=" * 65)
    print("MODULE 6.1 COMPLETED")
    print("=" * 65)

    print(
        f"\nOriginal records: {len(source_df)}"
    )

    print(
        f"Recommendation records: {len(catalog)}"
    )

    print(
        f"Excluded records: {removed_count}"
    )

    print(
        f"Unique manufacturers: {catalog['make'].nunique()}"
    )

    print(
        f"Recommendation features: {len(catalog.columns)}"
    )

    print("\nEngineered features:")

    for feature in summary["engineered_features"]:
        print(f"  - {feature}")

    print("\nValidation:")

    for key, value in summary["validation"].items():
        print(f"  {key}: {value}")

    print("\nGenerated files:")
    print(f"  {CATALOG_FILE}")
    print(f"  {SUMMARY_FILE}")

    print("\nModule 6.1 finished successfully!")


if __name__ == "__main__":
    main()
