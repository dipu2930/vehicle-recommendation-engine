
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.stats import randint, uniform

from sklearn.model_selection import (
    train_test_split,
    KFold,
    RandomizedSearchCV
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "automobile_clean.csv"
)

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "models"
    / "experiments"
    / "module_5_8"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_evaluation"
    / "module_5_8"
)

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

CV_SPLITS = 5
SEARCH_ITERATIONS = 25

TUNED_PIPELINE_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "gradient_boosting_tuned_pipeline.joblib"
)

CHAMPION_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_automobile_price_model.joblib"
)


# ==========================================================
# 3. HEADER
# ==========================================================

print("\n" + "=" * 70)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.8: FINAL CANDIDATE TRAINING")
print("=" * 70)


# ==========================================================
# 4. LOAD DATA
# ==========================================================

print("\nLoading automobile dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if "price" not in df.columns:
    raise ValueError("Price target column is missing.")

df["price"] = pd.to_numeric(
    df["price"],
    errors="coerce"
)

df = df.dropna(subset=["price"]).copy()

print(f"Usable records: {len(df)}")


# ==========================================================
# 5. FEATURE ENGINEERING
# ==========================================================

if {"horsepower", "curb-weight"}.issubset(df.columns):

    horsepower = pd.to_numeric(
        df["horsepower"],
        errors="coerce"
    )

    curb_weight = pd.to_numeric(
        df["curb-weight"],
        errors="coerce"
    )

    df["power_to_weight_ratio"] = (
        horsepower / curb_weight.replace(0, np.nan)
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

numeric_columns = [
    col for col in numeric_columns
    if col in df.columns
]

categorical_columns = [
    col for col in categorical_columns
    if col in df.columns
]

feature_columns = numeric_columns + categorical_columns

X = df[feature_columns].copy()
y = df["price"].copy()

for col in numeric_columns:
    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )


# ==========================================================
# 6. RECREATE ORIGINAL TRAIN/TEST SPLIT
# ==========================================================

print("\nRecreating original train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Features: {len(feature_columns)}")


# ==========================================================
# 7. LOAD TUNED PIPELINE TEMPLATE
# ==========================================================

print("\nLoading tuned Gradient Boosting pipeline...")

if not TUNED_PIPELINE_PATH.exists():
    raise FileNotFoundError(
        f"Tuned pipeline not found: {TUNED_PIPELINE_PATH}"
    )

pipeline_template = joblib.load(
    TUNED_PIPELINE_PATH
)

if not hasattr(pipeline_template, "named_steps"):
    raise ValueError("Expected a sklearn Pipeline.")

if not {"preprocessor", "model"}.issubset(
    set(pipeline_template.named_steps.keys())
):
    raise ValueError(
        "Pipeline must contain 'preprocessor' and 'model' steps."
    )

print("Pipeline loaded successfully.")


# ==========================================================
# 8. HYPERPARAMETER SEARCH SPACE
# ==========================================================

parameter_distributions = {
    "model__n_estimators": randint(100, 501),

    "model__learning_rate": uniform(0.01, 0.19),

    "model__max_depth": randint(2, 5),

    "model__min_samples_split": randint(2, 11),

    "model__min_samples_leaf": randint(1, 5),

    "model__subsample": uniform(0.7, 0.3),

    "model__max_features": [
        None,
        "sqrt",
        "log2"
    ]
}


# ==========================================================
# 9. CROSS-VALIDATION SEARCH
# ==========================================================

print("\n" + "=" * 70)
print("FINAL HYPERPARAMETER OPTIMIZATION")
print("=" * 70)

cv = KFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

search = RandomizedSearchCV(
    estimator=pipeline_template,

    param_distributions=parameter_distributions,

    n_iter=SEARCH_ITERATIONS,

    scoring="neg_root_mean_squared_error",

    cv=cv,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    verbose=1,

    refit=True,

    return_train_score=True
)

print("\nSearching for the final candidate parameters...")

search.fit(
    X_train,
    y_train
)

final_candidate = search.best_estimator_

best_cv_rmse = float(-search.best_score_)

print("\nBest CV RMSE:", round(best_cv_rmse, 2))

print("\nSelected parameters:")

for parameter, value in search.best_params_.items():
    print(f"{parameter}: {value}")


# ==========================================================
# 10. VALIDATION ON HELD-OUT TEST SET
# ==========================================================

print("\n" + "=" * 70)
print("HELD-OUT TEST EVALUATION")
print("=" * 70)

test_predictions = final_candidate.predict(X_test)

test_mae = float(
    mean_absolute_error(
        y_test,
        test_predictions
    )
)

test_rmse = float(
    np.sqrt(
        mean_squared_error(
            y_test,
            test_predictions
        )
    )
)

test_r2 = float(
    r2_score(
        y_test,
        test_predictions
    )
)

print(f"Test MAE: {test_mae:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")
print(f"Test R2: {test_r2:.4f}")


# ==========================================================
# 11. COMPARE WITH ORIGINAL CHAMPION
# ==========================================================

print("\n" + "=" * 70)
print("ORIGINAL CHAMPION COMPARISON")
print("=" * 70)

if not CHAMPION_PATH.exists():
    raise FileNotFoundError(
        f"Original champion not found: {CHAMPION_PATH}"
    )

champion = joblib.load(CHAMPION_PATH)

champion_predictions = champion.predict(X_test)

champion_mae = float(
    mean_absolute_error(
        y_test,
        champion_predictions
    )
)

champion_rmse = float(
    np.sqrt(
        mean_squared_error(
            y_test,
            champion_predictions
        )
    )
)

champion_r2 = float(
    r2_score(
        y_test,
        champion_predictions
    )
)

comparison_df = pd.DataFrame([
    {
        "Model": "Original Champion",
        "CV_RMSE": np.nan,
        "Test_MAE": champion_mae,
        "Test_RMSE": champion_rmse,
        "Test_R2": champion_r2
    },
    {
        "Model": "Final Tuned Candidate",
        "CV_RMSE": best_cv_rmse,
        "Test_MAE": test_mae,
        "Test_RMSE": test_rmse,
        "Test_R2": test_r2
    }
])

print(comparison_df.to_string(index=False))


# ==========================================================
# 12. SAVE FINAL CANDIDATE
# ==========================================================

candidate_path = (
    EXPERIMENT_DIR
    / "automobile_price_final_candidate.joblib"
)

joblib.dump(
    final_candidate,
    candidate_path
)

print("\nFinal candidate saved:")
print(candidate_path)


# ==========================================================
# 13. SAVE TEST PREDICTIONS
# ==========================================================

prediction_df = pd.DataFrame({
    "Actual_Price": y_test.to_numpy(),

    "Original_Predicted_Price":
        champion_predictions,

    "Final_Candidate_Predicted_Price":
        test_predictions
})

prediction_df["Candidate_Absolute_Error"] = np.abs(
    prediction_df["Actual_Price"]
    - prediction_df["Final_Candidate_Predicted_Price"]
)

prediction_path = (
    REPORT_DIR / "final_candidate_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ==========================================================
# 14. SAVE COMPARISON REPORT
# ==========================================================

comparison_path = (
    REPORT_DIR / "final_model_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)


# ==========================================================
# 15. DATASET FINGERPRINT
# ==========================================================

dataset_hash = hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest()


# ==========================================================
# 16. CREATE MODEL REGISTRY ENTRY
# ==========================================================

registry_path = (
    EXPERIMENT_DIR / "model_registry.json"
)

if registry_path.exists():

    with open(registry_path, "r") as file:
        registry = json.load(file)

else:

    registry = {
        "project": "Automobile Price Prediction",
        "models": []
    }


registry_entry = {
    "model_name": "Automobile Price Final Tuned Candidate",

    "model_version": "5.8",

    "model_type": "Gradient Boosting Regressor",

    "status": "experimental_candidate",

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_path": str(
        candidate_path.relative_to(PROJECT_ROOT)
    ),

    "dataset_path": str(
        DATA_PATH.relative_to(PROJECT_ROOT)
    ),

    "dataset_sha256": dataset_hash,

    "dataset_records": int(len(df)),

    "training_records": int(len(X_train)),

    "test_records": int(len(X_test)),

    "feature_count": int(len(feature_columns)),

    "features": feature_columns,

    "cv_folds": CV_SPLITS,

    "search_iterations": SEARCH_ITERATIONS,

    "best_cv_rmse": best_cv_rmse,

    "test_metrics": {
        "MAE": test_mae,
        "RMSE": test_rmse,
        "R2": test_r2
    },

    "original_champion_test_metrics": {
        "MAE": champion_mae,
        "RMSE": champion_rmse,
        "R2": champion_r2
    },

    "best_parameters": {
        key: (
            value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in search.best_params_.items()
    },

    "existing_champion_replaced": False
}


registry["models"].append(registry_entry)

with open(registry_path, "w") as file:

    json.dump(
        registry,
        file,
        indent=4
    )


# ==========================================================
# 17. SAVE FINAL SUMMARY
# ==========================================================

summary = {
    "module": "5.8",

    "experiment": "Final Candidate Training",

    "candidate_model": str(
        candidate_path.relative_to(PROJECT_ROOT)
    ),

    "training_records": int(len(X_train)),

    "test_records": int(len(X_test)),

    "best_cv_rmse": best_cv_rmse,

    "candidate_test_metrics": {
        "MAE": test_mae,
        "RMSE": test_rmse,
        "R2": test_r2
    },

    "original_champion_test_metrics": {
        "MAE": champion_mae,
        "RMSE": champion_rmse,
        "R2": champion_r2
    },

    "selected_parameters": registry_entry[
        "best_parameters"
    ],

    "automatic_champion_replacement": False,

    "status": "experimental_candidate"
}

summary_path = (
    REPORT_DIR / "module_5_8_summary.json"
)

with open(summary_path, "w") as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==========================================================
# 18. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("MODULE 5.8 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFinal candidate:")
print(candidate_path)

print("\nModel registry:")
print(registry_path)

print("\nReports:")
print(REPORT_DIR)

print("\nOriginal champion remains unchanged.")
print("No existing model was overwritten.")
print("Candidate status: EXPERIMENTAL")
