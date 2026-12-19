
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED = PROJECT_ROOT / "data" / "processed"
FEATURES_OUTPUT = PROCESSED / "features"
MODEL_OUTPUT = PROJECT_ROOT / "models" / "preprocessors"

FEATURES_OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# GENERAL HELPER FUNCTIONS
# --------------------------------------------------

def to_dense(matrix):
    """Convert sparse matrices to dense arrays when required."""
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)


def build_preprocessor(numeric_columns, categorical_columns):

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_columns:
        transformers.append(
            ("num", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(transformers=transformers)


def prepare_dataset(
    dataset_name,
    dataframe,
    target_column,
    numeric_columns,
    categorical_columns,
    stratify=False
):
    """Split, fit preprocessing on training data, and export features."""

    print(f"\n{'=' * 55}")
    print(f"Preparing: {dataset_name}")
    print(f"{'=' * 55}")

    output_dir = FEATURES_OUTPUT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Separate features and target
    X = dataframe.drop(columns=[target_column])
    y = dataframe[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y if stratify else None
    )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns
    )

    # Fit ONLY on training data to prevent data leakage
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Convert to dense arrays
    X_train_transformed = to_dense(X_train_transformed)
    X_test_transformed = to_dense(X_test_transformed)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out().tolist()

    # Create DataFrames
    X_train_df = pd.DataFrame(
        X_train_transformed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_df = pd.DataFrame(
        X_test_transformed,
        columns=feature_names,
        index=X_test.index
    )

    # Export transformed features
    X_train_df.to_csv(output_dir / "X_train.csv", index=False)
    X_test_df.to_csv(output_dir / "X_test.csv", index=False)

    # Export targets
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    # Save fitted preprocessor
    joblib.dump(
        preprocessor,
        MODEL_OUTPUT / f"{dataset_name}_preprocessor.joblib"
    )

    # Save feature names
    with open(output_dir / "feature_names.json", "w") as file:
        json.dump(feature_names, file, indent=4)

    print(f"Original records: {len(dataframe)}")
    print(f"Training records: {len(X_train_df)}")
    print(f"Testing records: {len(X_test_df)}")
    print(f"Original features: {X.shape[1]}")
    print(f"Processed features: {len(feature_names)}")
    print(f"Target: {target_column}")
    print(f"Saved to: {output_dir}")

    return {
        "dataset": dataset_name,
        "training_records": len(X_train_df),
        "testing_records": len(X_test_df),
        "processed_features": len(feature_names),
        "target": target_column
    }


# --------------------------------------------------
# AUTOMOBILE FEATURE ENGINEERING
# --------------------------------------------------

def process_automobile():

    file_path = PROCESSED / "automobile_clean.csv"
    df = pd.read_csv(file_path)

    # Remove records without a known target price
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"]).copy()

    # Derived feature
    df["power_to_weight_ratio"] = (
        pd.to_numeric(df["horsepower"], errors="coerce")
        / pd.to_numeric(df["curb-weight"], errors="coerce").replace(0, np.nan)
    )

    numeric_columns = [
        "symboling",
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
        "power_to_weight_ratio"
    ]

    categorical_columns = [
        "make",
        "fuel-type",
        "aspiration",
        "num-of-doors",
        "body-style",
        "drive-wheels",
        "engine-location",
        "engine-type",
        "num-of-cylinders",
        "fuel-system"
    ]

    return prepare_dataset(
        dataset_name="automobile",
        dataframe=df,
        target_column="price",
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns
    )


# --------------------------------------------------
# CAR EVALUATION FEATURE ENGINEERING
# --------------------------------------------------

def process_car_evaluation():

    file_path = PROCESSED / "car_evaluation_clean.csv"
    df = pd.read_csv(file_path)

    target_column = "class"

    categorical_columns = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

    return prepare_dataset(
        dataset_name="car_evaluation",
        dataframe=df,
        target_column=target_column,
        numeric_columns=[],
        categorical_columns=categorical_columns,
        stratify=True
    )


# --------------------------------------------------
# AUTO MPG FEATURE ENGINEERING
# --------------------------------------------------

def process_auto_mpg():

    file_path = PROCESSED / "auto_mpg_clean.csv"
    df = pd.read_csv(file_path)

    target_column = "mpg"

    numeric_columns = [
        "cylinders",
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year"
    ]

    categorical_columns = ["origin"]

    # Exclude car_name from the baseline model:
    # it is a high-cardinality descriptive identifier.

    return prepare_dataset(
        dataset_name="auto_mpg",
        dataframe=df,
        target_column=target_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns
    )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    summaries = []

    summaries.append(process_automobile())
    summaries.append(process_car_evaluation())
    summaries.append(process_auto_mpg())

    summary_df = pd.DataFrame(summaries)

    summary_path = FEATURES_OUTPUT / "feature_engineering_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nFeature engineering completed successfully!")
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
