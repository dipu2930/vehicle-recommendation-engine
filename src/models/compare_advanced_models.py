
from pathlib import Path
import json
import warnings
import inspect

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score
)

from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "automobile_clean.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "trained"

EXPERIMENT_DIR = (
    PROJECT_ROOT / "models" / "experiments" / "module_5_5"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "model_evaluation" / "module_5_5"
)

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n" + "=" * 65)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.5: ADVANCED MODEL COMPARISON")
print("=" * 65)

print("\nLoading automobile dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if "price" not in df.columns:
    raise ValueError("Target column 'price' is missing.")

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=["price"]).copy()


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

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

if not feature_columns:
    raise ValueError("No valid feature columns found.")

X = df[feature_columns].copy()
y = df["price"].copy()

for col in numeric_columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")


print(f"Dataset records: {len(df)}")
print(f"Numerical features: {len(numeric_columns)}")
print(f"Categorical features: {len(categorical_columns)}")
print(f"Total input features: {len(feature_columns)}")


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print(f"\nTraining records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

def create_one_hot_encoder(dense=False):

    parameters = inspect.signature(
        OneHotEncoder
    ).parameters

    if "sparse_output" in parameters:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=not dense
        )

    return OneHotEncoder(
        handle_unknown="ignore",
        sparse=not dense
    )


def create_preprocessor(dense=False):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", create_one_hot_encoder(dense=dense))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])


def create_model_pipeline(model, dense=False):

    return Pipeline([
        ("preprocessor", create_preprocessor(dense=dense)),
        ("model", model)
    ])


# --------------------------------------------------
# 6. CROSS-VALIDATION
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def calculate_cv_rmse(pipeline):

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    return -scores.mean()


# --------------------------------------------------
# 7. LOAD EXISTING MODELS
# --------------------------------------------------

print("\nLoading existing Module 5 models...")

existing_model_paths = {
    "Current Champion (Gradient Boosting Baseline)":
        MODEL_DIR / "best_automobile_price_model.joblib",

    "Linear Regression":
        MODEL_DIR / "linear_regression_pipeline.joblib",

    "Random Forest (Baseline)":
        MODEL_DIR / "random_forest_baseline_pipeline.joblib",

    "Random Forest (Tuned)":
        MODEL_DIR / "random_forest_tuned_pipeline.joblib",

    "Gradient Boosting (Tuned)":
        MODEL_DIR / "gradient_boosting_tuned_pipeline.joblib"
}

models_to_evaluate = {}

for model_name, model_path in existing_model_paths.items():

    if model_path.exists():

        try:
            models_to_evaluate[model_name] = joblib.load(model_path)

            print(f"Loaded: {model_name}")

        except Exception as error:

            print(f"Could not load {model_name}: {error}")

    else:

        print(f"Not found, skipping: {model_name}")


if "Current Champion (Gradient Boosting Baseline)" not in models_to_evaluate:

    raise FileNotFoundError(
        "The existing champion model was not found. "
        "Expected: models/trained/best_automobile_price_model.joblib"
    )


# --------------------------------------------------
# 8. DEFINE NEW ADVANCED MODELS
# --------------------------------------------------

print("\nPreparing advanced candidate models...")

advanced_models = {

    "Extra Trees Regressor": create_model_pipeline(
        ExtraTreesRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=42,
            n_jobs=1
        )
    ),

    "HistGradientBoosting": create_model_pipeline(
        HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=5,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42
        ),
        dense=True
    )
}

models_to_evaluate.update(advanced_models)


# --------------------------------------------------
# 9. EVALUATE ALL MODELS
# --------------------------------------------------

print("\n" + "=" * 65)
print("STARTING MODEL EVALUATION")
print("=" * 65)

results = []
new_candidate_models = {}

for model_name, pipeline in models_to_evaluate.items():

    print(f"\nEvaluating: {model_name}")

    try:

        # Cross-validation on training data only
        cv_rmse = calculate_cv_rmse(pipeline)

        # Fit on the same training split
        pipeline.fit(X_train, y_train)

        # Evaluate on the untouched test split
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        results.append({
            "Model": model_name,
            "CV_RMSE": cv_rmse,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        if model_name in advanced_models:
            new_candidate_models[model_name] = pipeline

        print(f"CV RMSE: {cv_rmse:.2f}")
        print(f"Test MAE: {mae:.2f}")
        print(f"Test RMSE: {rmse:.2f}")
        print(f"Test R2: {r2:.4f}")

    except Exception as error:

        print(f"Evaluation failed for {model_name}: {error}")


if not results:
    raise RuntimeError("No models were successfully evaluated.")


# --------------------------------------------------
# 10. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

# CV RMSE is the primary comparison metric.
results_df = results_df.sort_values(
    by="CV_RMSE",
    ascending=True
).reset_index(drop=True)

results_df.insert(
    0,
    "CV_Rank",
    range(1, len(results_df) + 1)
)

comparison_path = REPORT_DIR / "advanced_model_comparison.csv"

results_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 65)
print("ADVANCED MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))


# --------------------------------------------------
# 11. SAVE NEW CANDIDATE MODELS
# --------------------------------------------------

print("\nSaving new experimental models...")

for model_name, pipeline in new_candidate_models.items():

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".joblib"
    )

    save_path = EXPERIMENT_DIR / filename

    joblib.dump(
        pipeline,
        save_path
    )

    print(f"Saved: {save_path}")


# --------------------------------------------------
# 12. MODEL COMPARISON VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(11, 7))

plot_df = results_df.sort_values(
    by="CV_RMSE",
    ascending=True
)

plt.barh(
    plot_df["Model"],
    plot_df["CV_RMSE"]
)

plt.xlabel("5-Fold Cross-Validation RMSE")
plt.ylabel("Model")
plt.title("Advanced Automobile Model Comparison")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "advanced_model_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. BEST CROSS-VALIDATED CANDIDATE
# --------------------------------------------------

best_cv_model = results_df.iloc[0]

current_champion_result = results_df[
    results_df["Model"] ==
    "Current Champion (Gradient Boosting Baseline)"
]

print("\n" + "=" * 65)
print("CROSS-VALIDATION LEADER")
print("=" * 65)

print(f"Best CV model: {best_cv_model['Model']}")
print(f"Best CV RMSE: {best_cv_model['CV_RMSE']:.2f}")
print(f"Test RMSE: {best_cv_model['RMSE']:.2f}")
print(f"Test MAE: {best_cv_model['MAE']:.2f}")
print(f"Test R2: {best_cv_model['R2']:.4f}")


# --------------------------------------------------
# 14. COMPARE AGAINST CURRENT CHAMPION
# --------------------------------------------------

if not current_champion_result.empty:

    champion = current_champion_result.iloc[0]

    cv_improvement = (
        champion["CV_RMSE"] - best_cv_model["CV_RMSE"]
    )

    print("\nCURRENT CHAMPION COMPARISON")

    print(
        f"Champion CV RMSE: "
        f"{champion['CV_RMSE']:.2f}"
    )

    print(
        f"Best candidate CV RMSE: "
        f"{best_cv_model['CV_RMSE']:.2f}"
    )

    print(
        f"CV RMSE improvement: "
        f"{cv_improvement:.2f}"
    )

    if best_cv_model["Model"] == (
        "Current Champion (Gradient Boosting Baseline)"
    ):

        print("\nExisting champion remains the CV leader.")

    elif cv_improvement > 0:

        print(
            "\nA new model has a lower CV RMSE. "
            "It is a candidate for further validation."
        )

    else:

        print("\nNo improvement over the current champion.")


# --------------------------------------------------
# 15. SAVE EXPERIMENT SUMMARY
# --------------------------------------------------

summary = {
    "module": "5.5",
    "experiment": "Advanced Model Comparison",
    "dataset_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "numerical_features": int(len(numeric_columns)),
    "categorical_features": int(len(categorical_columns)),
    "cross_validation": "5-Fold KFold",
    "random_state": 42,
    "primary_selection_metric": "CV_RMSE",
    "cross_validation_leader": str(best_cv_model["Model"]),
    "leader_cv_rmse": float(best_cv_model["CV_RMSE"]),
    "leader_test_rmse": float(best_cv_model["RMSE"]),
    "leader_test_mae": float(best_cv_model["MAE"]),
    "leader_test_r2": float(best_cv_model["R2"]),
    "current_champion_preserved": True
}

summary_path = REPORT_DIR / "module_5_5_summary.json"

with open(summary_path, "w") as file:
    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 16. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("MODULE 5.5 COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"\nModels evaluated: {len(results_df)}")

print(f"\nComparison report:")
print(comparison_path)

print(f"\nComparison chart:")
print(REPORT_DIR / "advanced_model_comparison.png")

print(f"\nSummary:")
print(summary_path)

print(f"\nNew experimental models:")
print(EXPERIMENT_DIR)

print("\nIMPORTANT:")
print("The existing best_automobile_price_model.joblib was NOT overwritten.")
print("No previous reports or models were deleted.")
