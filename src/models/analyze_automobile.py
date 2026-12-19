
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "automobile_clean.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "trained"
    / "best_automobile_price_model.joblib"
)

REPORT_OUTPUT = (
    PROJECT_ROOT / "reports" / "model_evaluation"
    / "automobile"
)

REPORT_OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "price"
RANDOM_STATE = 42

# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\n" + "=" * 60)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.3: MODEL EXPLAINABILITY")
print("=" * 60)

print("\nLoading automobile dataset...")

df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found in dataset."
    )

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET]).copy()


X = df.drop(columns=[TARGET])
y = df[TARGET]

# Recreate the engineered feature used during training
X["power_to_weight_ratio"] = (
    pd.to_numeric(X["horsepower"], errors="coerce") /
    pd.to_numeric(X["curb-weight"], errors="coerce").replace(0, np.nan)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print(f"Dataset records: {len(df)}")
print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Features: {X.shape[1]}")

# ==================================================
# 3. LOAD SAVED MODEL
# ==================================================

print("\nLoading best automobile price model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# ==================================================
# 4. GENERATE PREDICTIONS
# ==================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-" * 40)
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# ==================================================
# 5. PREDICTION ERROR ANALYSIS
# ==================================================

print("\nGenerating prediction error analysis...")

residuals = y_test.to_numpy() - y_pred

absolute_errors = np.abs(residuals)

percentage_errors = np.where(
    y_test.to_numpy() != 0,
    (absolute_errors / np.abs(y_test.to_numpy())) * 100,
    np.nan
)

prediction_results = pd.DataFrame({
    "Actual_Price": y_test.to_numpy(),
    "Predicted_Price": y_pred,
    "Residual": residuals,
    "Absolute_Error": absolute_errors,
    "Percentage_Error": percentage_errors
})

prediction_results.to_csv(
    REPORT_OUTPUT / "prediction_errors.csv",
    index=False
)

prediction_results.to_csv(
    REPORT_OUTPUT / "residual_analysis.csv",
    index=False
)

print("Saved: prediction_errors.csv")
print("Saved: residual_analysis.csv")

# ==================================================
# 6. FEATURE IMPORTANCE
# ==================================================

print("\nCalculating feature importance...")

final_estimator = model.steps[-1][1]

if not hasattr(final_estimator, "feature_importances_"):
    raise ValueError(
        "The loaded model does not support tree-based "
        "feature importance."
    )

preprocessor = None

for _, step in model.steps[:-1]:
    if hasattr(step, "get_feature_names_out"):
        preprocessor = step

if preprocessor is None:
    raise ValueError(
        "Could not find preprocessing transformer."
    )

feature_names = preprocessor.get_feature_names_out()

importances = final_estimator.feature_importances_

if len(feature_names) != len(importances):
    raise ValueError(
        "Feature names and importance lengths do not match."
    )

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

feature_importance_df.to_csv(
    REPORT_OUTPUT / "feature_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print("-" * 50)

print(feature_importance_df.head(15).to_string(index=False))

# Feature importance visualization

top_features = feature_importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Vehicle Features")
plt.title("Top 15 Automobile Price Prediction Features")
plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "feature_importance.png",
    dpi=300
)

plt.close()

print("Saved: feature_importance.png")

# ==================================================
# 7. PERMUTATION IMPORTANCE
# ==================================================

print("\nCalculating permutation importance...")
print("This may take some time...")

permutation_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_root_mean_squared_error",
    n_repeats=30,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance_Mean": permutation_result.importances_mean,
    "Importance_Std": permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Importance_Mean",
    ascending=False
)

permutation_df.to_csv(
    REPORT_OUTPUT / "permutation_importance.csv",
    index=False
)

print("\nTOP 15 PERMUTATION FEATURES")
print("-" * 50)

print(permutation_df.head(15).to_string(index=False))

# Permutation importance visualization

top_permutation = permutation_df.head(15).sort_values(
    by="Importance_Mean",
    ascending=True
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_permutation["Feature"],
    top_permutation["Importance_Mean"],
    xerr=top_permutation["Importance_Std"],
    capsize=3
)

plt.axvline(x=0, linestyle="--", linewidth=1)

plt.xlabel("Decrease in Model Performance")
plt.ylabel("Vehicle Features")
plt.title("Permutation Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "permutation_importance.png",
    dpi=300
)

plt.close()

print("Saved: permutation_importance.png")

# ==================================================
# 8. ACTUAL VS PREDICTED VISUALIZATION
# ==================================================

print("\nGenerating actual vs predicted visualization...")

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.75
)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Automobile Prices")

plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

print("Saved: actual_vs_predicted.png")

# ==================================================
# 9. RESIDUAL PLOT
# ==================================================

print("\nGenerating residual plot...")

plt.figure(figsize=(9, 7))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.75
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("Residual Analysis")

plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "residual_plot.png",
    dpi=300
)

plt.close()

print("Saved: residual_plot.png")

# ==================================================
# 10. RESIDUAL DISTRIBUTION
# ==================================================

print("\nGenerating residual distribution...")

plt.figure(figsize=(9, 6))

plt.hist(
    residuals,
    bins=15,
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--"
)

plt.xlabel("Prediction Residual")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")

plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "residual_distribution.png",
    dpi=300
)

plt.close()

print("Saved: residual_distribution.png")

# ==================================================
# 11. ERROR SUMMARY
# ==================================================

print("\nERROR SUMMARY")
print("-" * 40)

print(f"Mean Residual: {np.mean(residuals):.2f}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Maximum Error: {np.max(absolute_errors):.2f}")
print(f"Minimum Error: {np.min(absolute_errors):.2f}")
print(
    f"Mean Absolute Percentage Error: "
    f"{np.nanmean(percentage_errors):.2f}%"
)

# ==================================================
# 12. SAVE ANALYSIS SUMMARY
# ==================================================

summary_path = REPORT_OUTPUT / "analysis_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("AUTOMOBILE PRICE PREDICTION\n")
    file.write("MODULE 5.3: MODEL ANALYSIS\n")
    file.write("=" * 50 + "\n\n")

    file.write("MODEL PERFORMANCE\n")
    file.write(f"MAE: {mae:.2f}\n")
    file.write(f"RMSE: {rmse:.2f}\n")
    file.write(f"R2 Score: {r2:.4f}\n\n")

    file.write("ERROR ANALYSIS\n")
    file.write(f"Mean Residual: {np.mean(residuals):.2f}\n")
    file.write(
        f"Maximum Absolute Error: "
        f"{np.max(absolute_errors):.2f}\n"
    )
    file.write(
        f"Mean Absolute Percentage Error: "
        f"{np.nanmean(percentage_errors):.2f}%\n\n"
    )

    file.write("TOP 15 IMPORTANT FEATURES\n")

    file.write(
        feature_importance_df.head(15).to_string(index=False)
    )

print("Saved: analysis_summary.txt")

# ==================================================
# 13. COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("AUTOMOBILE MODEL ANALYSIS COMPLETED!")
print("=" * 60)

print(f"\nModel: {MODEL_PATH}")
print(f"Reports: {REPORT_OUTPUT}")

print("\nGenerated analysis files:")
print("1. feature_importance.csv")
print("2. feature_importance.png")
print("3. permutation_importance.csv")
print("4. permutation_importance.png")
print("5. prediction_errors.csv")
print("6. residual_analysis.csv")
print("7. residual_plot.png")
print("8. residual_distribution.png")
print("9. actual_vs_predicted.png")
print("10. analysis_summary.txt")

print("\nModule 5.3 completed successfully!")
