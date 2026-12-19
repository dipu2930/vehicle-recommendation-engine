
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.stats import randint, uniform

from sklearn.base import clone
from sklearn.model_selection import KFold, RandomizedSearchCV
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

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_evaluation"
    / "module_5_7"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

OUTER_SPLITS = 5
INNER_SPLITS = 5
SEARCH_ITERATIONS = 25
RANDOM_STATE = 42


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("\n" + "=" * 70)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.7: NESTED CROSS-VALIDATION")
print("=" * 70)

print("\nLoading automobile dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if "price" not in df.columns:
    raise ValueError("Target column 'price' is missing.")

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=["price"]).copy()


# --------------------------------------------------
# 4. RECREATE FEATURE ENGINEERING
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
print(f"Total features: {len(feature_columns)}")


# --------------------------------------------------
# 5. LOAD EXISTING MODEL PIPELINES
# --------------------------------------------------

print("\nLoading existing model pipelines...")

baseline_path = (
    MODEL_DIR / "best_automobile_price_model.joblib"
)

tuned_path = (
    MODEL_DIR / "gradient_boosting_tuned_pipeline.joblib"
)

if not baseline_path.exists():
    raise FileNotFoundError(
        f"Original champion not found: {baseline_path}"
    )

if not tuned_path.exists():
    raise FileNotFoundError(
        f"Tuned Gradient Boosting model not found: {tuned_path}"
    )

baseline_pipeline = joblib.load(baseline_path)
tuned_pipeline = joblib.load(tuned_path)

print("Loaded original Gradient Boosting pipeline.")
print("Loaded tuned Gradient Boosting pipeline.")


# --------------------------------------------------
# 6. VALIDATE PIPELINE COMPATIBILITY
# --------------------------------------------------

required_steps = {"preprocessor", "model"}

for name, pipeline in [
    ("Original", baseline_pipeline),
    ("Tuned", tuned_pipeline)
]:

    if not hasattr(pipeline, "named_steps"):
        raise ValueError(f"{name} model is not a pipeline.")

    if not required_steps.issubset(
        set(pipeline.named_steps.keys())
    ):
        raise ValueError(
            f"{name} pipeline does not contain expected steps."
        )

    if not hasattr(
        pipeline.named_steps["model"],
        "get_params"
    ):
        raise ValueError(
            f"{name} pipeline model is not compatible."
        )

print("Pipeline compatibility checks passed.")


# --------------------------------------------------
# 7. NESTED CROSS-VALIDATION CONFIGURATION
# --------------------------------------------------

outer_cv = KFold(
    n_splits=OUTER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

inner_cv = KFold(
    n_splits=INNER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# 8. HYPERPARAMETER SEARCH SPACE
# --------------------------------------------------

parameter_distributions = {
    "model__n_estimators": randint(100, 501),

    "model__learning_rate": uniform(0.01, 0.19),

    "model__max_depth": randint(2, 5),

    "model__min_samples_split": randint(2, 11),

    "model__min_samples_leaf": randint(1, 5),

    "model__subsample": uniform(0.7, 0.3),

    "model__max_features": [None, "sqrt", "log2"]
}


# --------------------------------------------------
# 9. HELPER FUNCTIONS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),

        "R2": float(
            r2_score(actual, predicted)
        )
    }


def convert_to_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): convert_to_json_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            convert_to_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


# --------------------------------------------------
# 10. INITIALIZE RESULTS
# --------------------------------------------------

fold_results = []
parameter_results = []

oof_predictions = {
    "Original Gradient Boosting": np.zeros(len(X)),
    "Nested Tuned Gradient Boosting": np.zeros(len(X))
}

oof_counts = np.zeros(len(X), dtype=int)


# --------------------------------------------------
# 11. RUN NESTED CROSS-VALIDATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("STARTING NESTED CROSS-VALIDATION")
print("=" * 70)

print(f"Outer folds: {OUTER_SPLITS}")
print(f"Inner folds: {INNER_SPLITS}")
print(f"Random search iterations per outer fold: {SEARCH_ITERATIONS}")

for fold_number, (
    outer_train_indices,
    outer_valid_indices
) in enumerate(outer_cv.split(X, y), start=1):

    print("\n" + "-" * 65)
    print(f"OUTER FOLD {fold_number}/{OUTER_SPLITS}")
    print("-" * 65)

    X_outer_train = X.iloc[outer_train_indices]
    X_outer_valid = X.iloc[outer_valid_indices]

    y_outer_train = y.iloc[outer_train_indices]
    y_outer_valid = y.iloc[outer_valid_indices]

    print(f"Outer training records: {len(X_outer_train)}")
    print(f"Outer validation records: {len(X_outer_valid)}")


    # --------------------------------------------------
    # 11A. ORIGINAL GRADIENT BOOSTING
    # --------------------------------------------------

    print("\nTraining original Gradient Boosting...")

    baseline_model = clone(baseline_pipeline)

    baseline_model.fit(
        X_outer_train,
        y_outer_train
    )

    baseline_predictions = baseline_model.predict(
        X_outer_valid
    )

    baseline_metrics = calculate_metrics(
        y_outer_valid,
        baseline_predictions
    )

    fold_results.append({
        "Fold": fold_number,
        "Model": "Original Gradient Boosting",
        **baseline_metrics
    })

    oof_predictions[
        "Original Gradient Boosting"
    ][outer_valid_indices] = baseline_predictions

    print(
        f"Original RMSE: {baseline_metrics['RMSE']:.2f}"
    )

    print(
        f"Original MAE: {baseline_metrics['MAE']:.2f}"
    )


    # --------------------------------------------------
    # 11B. INNER HYPERPARAMETER TUNING
    # --------------------------------------------------

    print("\nStarting inner hyperparameter search...")

    inner_search = RandomizedSearchCV(
        estimator=clone(tuned_pipeline),

        param_distributions=parameter_distributions,

        n_iter=SEARCH_ITERATIONS,

        scoring="neg_root_mean_squared_error",

        cv=inner_cv,

        random_state=RANDOM_STATE + fold_number,

        n_jobs=-1,

        verbose=0,

        refit=True
    )

    inner_search.fit(
        X_outer_train,
        y_outer_train
    )

    print(
        f"Best inner CV RMSE: {-inner_search.best_score_:.2f}"
    )

    print("Selected parameters:")
    print(inner_search.best_params_)


    # --------------------------------------------------
    # 11C. OUTER VALIDATION OF TUNED MODEL
    # --------------------------------------------------

    tuned_predictions = inner_search.best_estimator_.predict(
        X_outer_valid
    )

    tuned_metrics = calculate_metrics(
        y_outer_valid,
        tuned_predictions
    )

    fold_results.append({
        "Fold": fold_number,
        "Model": "Nested Tuned Gradient Boosting",
        **tuned_metrics
    })

    oof_predictions[
        "Nested Tuned Gradient Boosting"
    ][outer_valid_indices] = tuned_predictions

    print(
        f"Tuned outer RMSE: {tuned_metrics['RMSE']:.2f}"
    )

    print(
        f"Tuned outer MAE: {tuned_metrics['MAE']:.2f}"
    )


    # --------------------------------------------------
    # 11D. SAVE FOLD PARAMETER DETAILS
    # --------------------------------------------------

    parameter_results.append({
        "Fold": fold_number,
        "Inner_CV_RMSE": float(-inner_search.best_score_),
        "Best_Parameters": convert_to_json_safe(
            inner_search.best_params_
        )
    })


    # --------------------------------------------------
    # 11E. RECORD OOF COUNTS
    # --------------------------------------------------

    oof_counts[outer_valid_indices] += 1


# --------------------------------------------------
# 12. CHECK OUTER VALIDATION COVERAGE
# --------------------------------------------------

if not np.all(oof_counts == 1):
    raise RuntimeError(
        "Each record must receive exactly one outer-fold prediction."
    )

print("\nAll records received exactly one outer validation prediction.")


# --------------------------------------------------
# 13. SAVE FOLD-WISE RESULTS
# --------------------------------------------------

fold_df = pd.DataFrame(fold_results)

fold_path = REPORT_DIR / "nested_cv_fold_results.csv"

fold_df.to_csv(
    fold_path,
    index=False
)


# --------------------------------------------------
# 14. CREATE SUMMARY TABLE
# --------------------------------------------------

summary_rows = []

for model_name in fold_df["Model"].unique():

    model_data = fold_df[
        fold_df["Model"] == model_name
    ]

    summary_rows.append({
        "Model": model_name,

        "Mean_RMSE": model_data["RMSE"].mean(),

        "Std_RMSE": model_data["RMSE"].std(),

        "Mean_MAE": model_data["MAE"].mean(),

        "Std_MAE": model_data["MAE"].std(),

        "Mean_R2": model_data["R2"].mean(),

        "Std_R2": model_data["R2"].std(),

        "Best_RMSE": model_data["RMSE"].min(),

        "Worst_RMSE": model_data["RMSE"].max()
    })

summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df.sort_values(
    by="Mean_RMSE",
    ascending=True
).reset_index(drop=True)

summary_path = REPORT_DIR / "nested_cv_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 70)
print("NESTED CROSS-VALIDATION SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))


# --------------------------------------------------
# 15. PAIRED OUTER FOLD COMPARISON
# --------------------------------------------------

baseline_folds = (
    fold_df[
        fold_df["Model"] == "Original Gradient Boosting"
    ]
    .sort_values("Fold")
    .reset_index(drop=True)
)

tuned_folds = (
    fold_df[
        fold_df["Model"] == "Nested Tuned Gradient Boosting"
    ]
    .sort_values("Fold")
    .reset_index(drop=True)
)

paired_df = pd.DataFrame({
    "Fold": baseline_folds["Fold"],

    "Original_RMSE": baseline_folds["RMSE"],

    "Nested_Tuned_RMSE": tuned_folds["RMSE"]
})

paired_df["RMSE_Improvement"] = (
    paired_df["Original_RMSE"]
    - paired_df["Nested_Tuned_RMSE"]
)

paired_path = REPORT_DIR / "nested_cv_paired_comparison.csv"

paired_df.to_csv(
    paired_path,
    index=False
)

wins = int(
    (paired_df["RMSE_Improvement"] > 0).sum()
)

losses = int(
    (paired_df["RMSE_Improvement"] < 0).sum()
)

ties = int(
    (paired_df["RMSE_Improvement"] == 0).sum()
)

mean_improvement = float(
    paired_df["RMSE_Improvement"].mean()
)

print("\n" + "=" * 70)
print("PAIRED OUTER FOLD COMPARISON")
print("=" * 70)

print(paired_df.to_string(index=False))

print(f"\nNested tuned model wins: {wins}/{OUTER_SPLITS}")
print(f"Original model wins: {losses}/{OUTER_SPLITS}")
print(f"Ties: {ties}/{OUTER_SPLITS}")
print(f"Mean RMSE improvement: {mean_improvement:.2f}")


# --------------------------------------------------
# 16. OUT-OF-FOLD PREDICTION REPORT
# --------------------------------------------------

oof_df = pd.DataFrame({
    "Actual_Price": y.to_numpy(),

    "Original_Predicted_Price":
        oof_predictions["Original Gradient Boosting"],

    "Nested_Tuned_Predicted_Price":
        oof_predictions["Nested Tuned Gradient Boosting"]
})

oof_df["Original_Absolute_Error"] = np.abs(
    oof_df["Actual_Price"]
    - oof_df["Original_Predicted_Price"]
)

oof_df["Nested_Tuned_Absolute_Error"] = np.abs(
    oof_df["Actual_Price"]
    - oof_df["Nested_Tuned_Predicted_Price"]
)

oof_path = REPORT_DIR / "nested_cv_oof_predictions.csv"

oof_df.to_csv(
    oof_path,
    index=False
)


# --------------------------------------------------
# 17. OVERALL OOF METRICS
# --------------------------------------------------

oof_metrics = {}

for model_name, prediction_key in [
    (
        "Original Gradient Boosting",
        "Original_Predicted_Price"
    ),
    (
        "Nested Tuned Gradient Boosting",
        "Nested_Tuned_Predicted_Price"
    )
]:

    metrics = calculate_metrics(
        oof_df["Actual_Price"],
        oof_df[prediction_key]
    )

    oof_metrics[model_name] = metrics


print("\n" + "=" * 70)
print("AGGREGATED OUTER OOF METRICS")
print("=" * 70)

for model_name, metrics in oof_metrics.items():

    print(f"\n{model_name}")

    print(f"OOF MAE: {metrics['MAE']:.2f}")
    print(f"OOF RMSE: {metrics['RMSE']:.2f}")
    print(f"OOF R2: {metrics['R2']:.4f}")


# --------------------------------------------------
# 18. SAVE SELECTED PARAMETERS
# --------------------------------------------------

parameters_path = REPORT_DIR / "nested_cv_selected_parameters.json"

with open(parameters_path, "w") as file:

    json.dump(
        parameter_results,
        file,
        indent=4
    )


# --------------------------------------------------
# 19. FINAL INTERPRETATION
# --------------------------------------------------

original_mean = float(
    summary_df.loc[
        summary_df["Model"] == "Original Gradient Boosting",
        "Mean_RMSE"
    ].iloc[0]
)

tuned_mean = float(
    summary_df.loc[
        summary_df["Model"] == "Nested Tuned Gradient Boosting",
        "Mean_RMSE"
    ].iloc[0]
)

if tuned_mean < original_mean:

    cv_leader = "Nested Tuned Gradient Boosting"

    interpretation = (
        "Nested tuning achieved a lower average outer-fold RMSE. "
        "It is the leading candidate, but the limited dataset means "
        "further external validation is desirable."
    )

elif original_mean < tuned_mean:

    cv_leader = "Original Gradient Boosting"

    interpretation = (
        "The original Gradient Boosting model achieved a lower "
        "average outer-fold RMSE. The nested tuning procedure did "
        "not demonstrate an improvement."
    )

else:

    cv_leader = "Tie"

    interpretation = (
        "Both approaches achieved the same average outer-fold RMSE."
    )


# --------------------------------------------------
# 20. SAVE FINAL SUMMARY
# --------------------------------------------------

final_summary = {
    "module": "5.7",

    "experiment": "Nested Cross-Validation",

    "dataset_records": int(len(df)),

    "outer_folds": OUTER_SPLITS,

    "inner_folds": INNER_SPLITS,

    "random_search_iterations_per_outer_fold":
        SEARCH_ITERATIONS,

    "random_state": RANDOM_STATE,

    "original_mean_outer_rmse": original_mean,

    "nested_tuned_mean_outer_rmse": tuned_mean,

    "nested_cv_leader": cv_leader,

    "nested_tuned_outer_fold_wins": wins,

    "original_outer_fold_wins": losses,

    "mean_outer_fold_rmse_improvement": mean_improvement,

    "aggregated_outer_oof_metrics": oof_metrics,

    "interpretation": interpretation,

    "existing_champion_preserved": True,

    "automatic_model_replacement": False
}

json_summary_path = REPORT_DIR / "module_5_7_summary.json"

with open(json_summary_path, "w") as file:

    json.dump(
        final_summary,
        file,
        indent=4
    )


# --------------------------------------------------
# 21. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 70)
print("MODULE 5.7 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nNested CV leader: {cv_leader}")

print(f"Original mean RMSE: {original_mean:.2f}")

print(f"Nested tuned mean RMSE: {tuned_mean:.2f}")

print(f"\nInterpretation:")
print(interpretation)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nExisting champion model was NOT overwritten.")
print("Previous models and reports were NOT deleted.")
