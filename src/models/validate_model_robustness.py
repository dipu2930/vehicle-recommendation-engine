
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split, RepeatedKFold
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
    / "module_5_6"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n" + "=" * 65)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.6: MODEL ROBUSTNESS VALIDATION")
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
# 3. RECREATE FEATURE ENGINEERING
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


# --------------------------------------------------
# 4. SAME TRAIN-TEST SPLIT AS PREVIOUS MODULES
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
# 5. LOAD THE TWO MODELS
# --------------------------------------------------

print("\nLoading Gradient Boosting models...")

model_paths = {
    "Original Gradient Boosting": (
        MODEL_DIR / "best_automobile_price_model.joblib"
    ),

    "Tuned Gradient Boosting": (
        MODEL_DIR / "gradient_boosting_tuned_pipeline.joblib"
    )
}

for name, path in model_paths.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Required model not found: {path}"
        )

models = {
    name: joblib.load(path)
    for name, path in model_paths.items()
}

for name in models:
    print(f"Loaded: {name}")


# --------------------------------------------------
# 6. REPEATED CROSS-VALIDATION CONFIGURATION
# --------------------------------------------------

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

print("\nCross-validation configuration:")
print("Splits per repetition: 5")
print("Number of repetitions: 10")
print("Total validation folds: 50")


# --------------------------------------------------
# 7. REPEATED CROSS-VALIDATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("STARTING ROBUSTNESS VALIDATION")
print("=" * 65)

fold_results = []

# Accumulate out-of-fold predictions.
# Every training record receives one prediction per repetition.
oof_predictions = {
    name: np.zeros(len(X_train), dtype=float)
    for name in models
}

oof_counts = np.zeros(len(X_train), dtype=int)

for fold_number, (train_indices, validation_indices) in enumerate(
    cv.split(X_train, y_train),
    start=1
):

    X_fold_train = X_train.iloc[train_indices]
    X_fold_valid = X_train.iloc[validation_indices]

    y_fold_train = y_train.iloc[train_indices]
    y_fold_valid = y_train.iloc[validation_indices]

    print(f"\nProcessing fold {fold_number}/50")

    for model_name, original_pipeline in models.items():

        pipeline = clone(original_pipeline)

        pipeline.fit(
            X_fold_train,
            y_fold_train
        )

        predictions = pipeline.predict(X_fold_valid)

        rmse = np.sqrt(
            mean_squared_error(
                y_fold_valid,
                predictions
            )
        )

        mae = mean_absolute_error(
            y_fold_valid,
            predictions
        )

        r2 = r2_score(
            y_fold_valid,
            predictions
        )

        fold_results.append({
            "Fold": fold_number,
            "Model": model_name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        oof_predictions[model_name][validation_indices] += predictions

        print(
            f"{model_name}: "
            f"RMSE={rmse:.2f}, MAE={mae:.2f}"
        )

    oof_counts[validation_indices] += 1


# --------------------------------------------------
# 8. SAVE FOLD-WISE RESULTS
# --------------------------------------------------

fold_df = pd.DataFrame(fold_results)

fold_path = REPORT_DIR / "repeated_cv_fold_results.csv"

fold_df.to_csv(
    fold_path,
    index=False
)


# --------------------------------------------------
# 9. CROSS-VALIDATION SUMMARY
# --------------------------------------------------

summary_rows = []

for model_name in models:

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

summary_df.insert(
    0,
    "Rank",
    range(1, len(summary_df) + 1)
)

summary_path = REPORT_DIR / "robustness_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("REPEATED CROSS-VALIDATION SUMMARY")
print("=" * 65)

print(summary_df.to_string(index=False))


# --------------------------------------------------
# 10. PAIRED FOLD-WISE COMPARISON
# --------------------------------------------------

baseline_results = (
    fold_df[
        fold_df["Model"] == "Original Gradient Boosting"
    ]
    .sort_values("Fold")
    .reset_index(drop=True)
)

tuned_results = (
    fold_df[
        fold_df["Model"] == "Tuned Gradient Boosting"
    ]
    .sort_values("Fold")
    .reset_index(drop=True)
)

paired_comparison = pd.DataFrame({
    "Fold": baseline_results["Fold"],
    "Original_RMSE": baseline_results["RMSE"],
    "Tuned_RMSE": tuned_results["RMSE"],
    "RMSE_Improvement": (
        baseline_results["RMSE"] - tuned_results["RMSE"]
    )
})

# Positive improvement means tuned model has lower RMSE.
paired_path = REPORT_DIR / "paired_model_comparison.csv"

paired_comparison.to_csv(
    paired_path,
    index=False
)

improvements = paired_comparison["RMSE_Improvement"].to_numpy()

tuned_wins = int(np.sum(improvements > 0))
baseline_wins = int(np.sum(improvements < 0))
ties = int(np.sum(improvements == 0))

mean_improvement = float(np.mean(improvements))
median_improvement = float(np.median(improvements))


# --------------------------------------------------
# 11. BOOTSTRAP CONFIDENCE INTERVAL
# --------------------------------------------------

rng = np.random.default_rng(42)

bootstrap_means = []

for _ in range(10000):

    sample = rng.choice(
        improvements,
        size=len(improvements),
        replace=True
    )

    bootstrap_means.append(
        np.mean(sample)
    )

ci_lower, ci_upper = np.percentile(
    bootstrap_means,
    [2.5, 97.5]
)

print("\n" + "=" * 65)
print("PAIRED MODEL COMPARISON")
print("=" * 65)

print(f"Mean RMSE improvement: {mean_improvement:.2f}")
print(f"Median RMSE improvement: {median_improvement:.2f}")

print(f"Tuned model wins: {tuned_wins}/50 folds")
print(f"Original model wins: {baseline_wins}/50 folds")
print(f"Ties: {ties}/50 folds")

print(
    "Bootstrap 95% interval for mean RMSE improvement: "
    f"[{ci_lower:.2f}, {ci_upper:.2f}]"
)


# --------------------------------------------------
# 12. AGGREGATE OUT-OF-FOLD PREDICTIONS
# --------------------------------------------------

if not np.all(oof_counts == 10):
    raise RuntimeError(
        "Unexpected OOF prediction counts. "
        "Each training record should have 10 predictions."
    )

oof_final = {}

for model_name in models:

    oof_final[model_name] = (
        oof_predictions[model_name] / oof_counts
    )


# --------------------------------------------------
# 13. PRICE SEGMENT ERROR ANALYSIS
# --------------------------------------------------

price_segments = [
    ("Below 10K", 0, 10000),
    ("10K-20K", 10000, 20000),
    ("Above 20K", 20000, np.inf)
]

segment_rows = []

for segment_name, lower, upper in price_segments:

    mask = (
        (y_train.to_numpy() >= lower)
        & (y_train.to_numpy() < upper)
    )

    if not np.any(mask):
        continue

    actual = y_train.to_numpy()[mask]

    for model_name in models:

        predictions = oof_final[model_name][mask]

        segment_rows.append({
            "Price_Segment": segment_name,
            "Model": model_name,
            "Records": int(mask.sum()),
            "MAE": mean_absolute_error(
                actual,
                predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    actual,
                    predictions
                )
            ),
            "Mean_Residual": float(
                np.mean(actual - predictions)
            )
        })

segment_df = pd.DataFrame(segment_rows)

segment_path = REPORT_DIR / "price_segment_robustness.csv"

segment_df.to_csv(
    segment_path,
    index=False
)

print("\n" + "=" * 65)
print("PRICE SEGMENT ROBUSTNESS")
print("=" * 65)

print(segment_df.to_string(index=False))


# --------------------------------------------------
# 14. CROSS-VALIDATION RMSE DISTRIBUTION CHART
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plot_data = [
    fold_df[
        fold_df["Model"] == model_name
    ]["RMSE"].to_numpy()
    for model_name in models
]

plt.boxplot(
    plot_data,
    tick_labels=list(models.keys())
)

plt.ylabel("RMSE")
plt.title("Repeated Cross-Validation RMSE Distribution")
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "repeated_cv_rmse_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 15. PRICE SEGMENT COMPARISON CHART
# --------------------------------------------------

segment_pivot = segment_df.pivot(
    index="Price_Segment",
    columns="Model",
    values="MAE"
)

segment_pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylabel("Mean Absolute Error")
plt.xlabel("Price Segment")
plt.title("Price Segment Error Comparison")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "price_segment_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 16. FINAL ROBUSTNESS DECISION
# --------------------------------------------------

baseline_mean = float(
    summary_df.loc[
        summary_df["Model"] == "Original Gradient Boosting",
        "Mean_RMSE"
    ].iloc[0]
)

tuned_mean = float(
    summary_df.loc[
        summary_df["Model"] == "Tuned Gradient Boosting",
        "Mean_RMSE"
    ].iloc[0]
)

if tuned_mean < baseline_mean:
    cv_leader = "Tuned Gradient Boosting"
else:
    cv_leader = "Original Gradient Boosting"

# This interval is descriptive, not a formal independent-sample test.
if ci_lower > 0:
    robustness_interpretation = (
        "The tuned model shows a positive paired RMSE improvement "
        "across the bootstrap interval."
    )

elif ci_upper < 0:
    robustness_interpretation = (
        "The original model shows a positive paired RMSE improvement "
        "across the bootstrap interval."
    )

else:
    robustness_interpretation = (
        "The bootstrap interval includes zero. "
        "The difference is not clearly separated from zero."
    )


# --------------------------------------------------
# 17. SAVE FINAL JSON SUMMARY
# --------------------------------------------------

final_summary = {
    "module": "5.6",
    "experiment": "Statistical Model Robustness Validation",
    "dataset_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "cross_validation": {
        "method": "RepeatedKFold",
        "splits": 5,
        "repetitions": 10,
        "total_folds": 50,
        "random_state": 42
    },
    "original_model_mean_rmse": baseline_mean,
    "tuned_model_mean_rmse": tuned_mean,
    "cross_validation_leader": cv_leader,
    "mean_paired_rmse_improvement": mean_improvement,
    "median_paired_rmse_improvement": median_improvement,
    "tuned_model_wins": tuned_wins,
    "original_model_wins": baseline_wins,
    "ties": ties,
    "bootstrap_95_percent_interval": {
        "lower": float(ci_lower),
        "upper": float(ci_upper)
    },
    "interpretation": robustness_interpretation,
    "existing_champion_preserved": True,
    "automatic_model_replacement": False
}

json_path = REPORT_DIR / "module_5_6_summary.json"

with open(json_path, "w") as file:
    json.dump(final_summary, file, indent=4)


# --------------------------------------------------
# 18. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("MODULE 5.6 COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"\nCross-validation leader: {cv_leader}")

print(f"Original mean RMSE: {baseline_mean:.2f}")
print(f"Tuned mean RMSE: {tuned_mean:.2f}")

print(f"\nInterpretation:")
print(robustness_interpretation)

print("\nReports generated:")
print(REPORT_DIR)

print("\nExisting champion model was NOT overwritten.")
print("Previous reports and models were NOT deleted.")
