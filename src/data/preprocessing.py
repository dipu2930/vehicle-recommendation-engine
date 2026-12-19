
import pandas as pd
import json
from pathlib import Path

# ==========================================
# PROJECT DIRECTORIES
# ==========================================

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

PROCESSED.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. DATASET REPORTING
# ==========================================

def report_dataset(name, df):

    print("\n" + "=" * 45)
    print(f"DATASET: {name}")
    print("=" * 45)

    print("Shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())


# ==========================================
# 2. DATA VALIDATION
# ==========================================

def validate_dataset(name, df):

    assert not df.empty, f"{name} is empty!"

    assert df.columns.is_unique, (
        f"{name} contains duplicate column names!"
    )

    print(f"\n{name} validation")
    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Data types:\n", df.dtypes)

    print("Validation successful!")


# ==========================================
# 3. DATA QUALITY REPORT
# ==========================================

quality_reports = []


def save_data_report(name, df):

    report = {
        "dataset": name,
        "records": len(df),
        "features": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }

    quality_reports.append(report)

    print("\nData Quality Report:")
    print(report)

    return report


def export_quality_reports():

    report_df = pd.DataFrame(quality_reports)

    report_df.to_csv(
        PROCESSED / "data_quality_report.csv",
        index=False
    )

    print("\nData quality report exported successfully!")


# ==========================================
# 4. CLEANING DECISIONS LOG
# ==========================================

cleaning_log = {
    "automobile": {
        "bore": "Median imputation",
        "stroke": "Median imputation",
        "horsepower": "Median imputation",
        "peak-rpm": "Median imputation",
        "num-of-doors": "Mode imputation",
        "normalized-losses": "Missing values preserved",
        "price": "Missing target values preserved",
        "duplicates": "Exact duplicates removed"
    },

    "car_evaluation": {
        "categorical_values": "Whitespace removed and lowercased",
        "duplicates": "Exact duplicates removed"
    },

    "auto_mpg": {
        "horsepower": "Median imputation",
        "car_name": "Whitespace removed; capitalization preserved",
        "duplicates": "Exact duplicates removed"
    }
}


def export_cleaning_log():

    with open(
        PROCESSED / "cleaning_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            cleaning_log,
            file,
            indent=4
        )

    print("Cleaning log exported successfully!")


# ==========================================
# 5. AUTOMOBILE DATASET
# ==========================================

AUTO_COLUMNS = [
    "symboling", "normalized-losses", "make", "fuel-type",
    "aspiration", "num-of-doors", "body-style", "drive-wheels",
    "engine-location", "wheel-base", "length", "width", "height",
    "curb-weight", "engine-type", "num-of-cylinders", "engine-size",
    "fuel-system", "bore", "stroke", "compression-ratio",
    "horsepower", "peak-rpm", "city-mpg", "highway-mpg", "price"
]

auto = pd.read_csv(
    RAW / "automobile" / "imports-85.data",
    header=None,
    names=AUTO_COLUMNS,
    na_values="?"
).copy()


numeric_auto = [
    "symboling", "normalized-losses", "wheel-base", "length",
    "width", "height", "curb-weight", "engine-size", "bore",
    "stroke", "compression-ratio", "horsepower", "peak-rpm",
    "city-mpg", "highway-mpg", "price"
]

for col in numeric_auto:

    auto[col] = pd.to_numeric(
        auto[col],
        errors="coerce"
    )


# Fill selected numerical missing values
for col in ["bore", "stroke", "horsepower", "peak-rpm"]:

    auto[col] = auto[col].fillna(
        auto[col].median()
    )


# Fill missing doors using mode
door_mode = auto["num-of-doors"].mode()

if not door_mode.empty:

    auto["num-of-doors"] = auto["num-of-doors"].fillna(
        door_mode.iloc[0]
    )


# Standardize categorical columns
for col in auto.select_dtypes(
    include=["object", "str"]
).columns:

    auto[col] = auto[col].str.strip().str.lower()


# Remove exact duplicates
auto = auto.drop_duplicates().reset_index(drop=True)


# Validate and save
validate_dataset("AUTOMOBILE", auto)

save_data_report("AUTOMOBILE", auto)

auto.to_csv(
    PROCESSED / "automobile_clean.csv",
    index=False
)

report_dataset("AUTOMOBILE", auto)


# ==========================================
# 6. CAR EVALUATION DATASET
# ==========================================

CAR_COLUMNS = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]

car = pd.read_csv(
    RAW / "car_evaluation" / "car.data",
    header=None,
    names=CAR_COLUMNS
).copy()


# Standardize categorical values
for col in car.select_dtypes(
    include=["object", "str"]
).columns:

    car[col] = car[col].str.strip().str.lower()


# Remove exact duplicates
car = car.drop_duplicates().reset_index(drop=True)


# Validate and save
validate_dataset("CAR EVALUATION", car)

save_data_report("CAR EVALUATION", car)

car.to_csv(
    PROCESSED / "car_evaluation_clean.csv",
    index=False
)

report_dataset("CAR EVALUATION", car)


# ==========================================
# 7. AUTO MPG DATASET
# ==========================================

MPG_COLUMNS = [
    "mpg", "cylinders", "displacement", "horsepower",
    "weight", "acceleration", "model_year", "origin", "car_name"
]

mpg = pd.read_csv(
    RAW / "auto_mpg" / "auto-mpg.data",
    sep=r"\s+",
    header=None,
    names=MPG_COLUMNS,
    na_values="?",
    quotechar='"'
).copy()


numeric_mpg = [
    "mpg", "cylinders", "displacement", "horsepower",
    "weight", "acceleration", "model_year", "origin"
]

for col in numeric_mpg:

    mpg[col] = pd.to_numeric(
        mpg[col],
        errors="coerce"
    )


# Fill missing horsepower
mpg["horsepower"] = mpg["horsepower"].fillna(
    mpg["horsepower"].median()
)


# Clean car names without changing capitalization
mpg["car_name"] = mpg["car_name"].str.strip()


# Remove exact duplicates
mpg = mpg.drop_duplicates().reset_index(drop=True)


# Validate and save
validate_dataset("AUTO MPG", mpg)

save_data_report("AUTO MPG", mpg)

mpg.to_csv(
    PROCESSED / "auto_mpg_clean.csv",
    index=False
)

report_dataset("AUTO MPG", mpg)


# ==========================================
# 8. EXPORT REPORTS
# ==========================================

export_quality_reports()

export_cleaning_log()


# ==========================================
# 9. FINAL STATUS
# ==========================================

print("\n" + "=" * 45)
print("ALL DATASETS PREPROCESSED SUCCESSFULLY!")
print("=" * 45)

print("\nProcessed files:")

for file in PROCESSED.glob("*"):
    print(file.name)
