
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# MODULE 5.4: MANUFACTURER-WISE ERROR INVESTIGATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "automobile_clean.csv"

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
MAKE = "make"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 65)
print("AUTOMOBILE PRICE PREDICTION")
print("MODULE 5.4: ERROR INVESTIGATION")
print("=" * 65)

print("\nLoading automobile dataset...")

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

if MAKE not in df.columns:
    raise ValueError(f"Manufacturer column '{MAKE}' not found.")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df.dropna(subset=[TARGET]).copy()
df = df.reset_index(drop=True)

print(f"Usable records: {len(df)}")

# ============================================================
# 2. RECREATE ORIGINAL TRAIN-TEST SPLIT
# ============================================================

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Recreate feature engineering used during training
X["power_to_weight_ratio"] = (
    pd.to_numeric(X["horsepower"], errors="coerce")
    /
    pd.to_numeric(X["curb-weight"], errors="coerce")
    .replace(0, np.nan)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

# Retain corresponding manufacturer information
train_indices = X_train.index
test_indices = X_test.index

train_makes = df.loc[train_indices, MAKE].reset_index(drop=True)
test_makes = df.loc[test_indices, MAKE].reset_index(drop=True)

y_test = y_test.reset_index(drop=True)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Features: {X_train.shape[1]}")

# ============================================================
# 3. LOAD SAVED MODEL
# ============================================================

print("\nLoading saved automobile model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# ============================================================
# 4. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

results = pd.DataFrame({
    "Manufacturer": test_makes,
    "Actual_Price": y_test,
    "Predicted_Price": predictions
})

results["Residual"] = (
    results["Actual_Price"] - results["Predicted_Price"]
)

results["Absolute_Error"] = results["Residual"].abs()

results["Percentage_Error"] = (
    results["Absolute_Error"]
    / results["Actual_Price"].replace(0, np.nan)
) * 100

results["Prediction_Direction"] = np.where(
    results["Residual"] > 0,
    "Underprediction",
    np.where(
        results["Residual"] < 0,
        "Overprediction",
        "Exact Prediction"
    )
)

# ============================================================
# 5. OVERALL MODEL PERFORMANCE
# ============================================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n" + "=" * 65)
print("OVERALL MODEL PERFORMANCE")
print("=" * 65)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# ============================================================
# 6. MANUFACTURER-WISE ERROR ANALYSIS
# ============================================================

print("\nAnalyzing manufacturer-wise errors...")

manufacturer_analysis = (
    results.groupby("Manufacturer")
    .agg(
        Test_Cars=("Actual_Price", "count"),
        Average_Actual_Price=("Actual_Price", "mean"),
        Average_Predicted_Price=("Predicted_Price", "mean"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
        Mean_Residual=("Residual", "mean"),
        Average_Percentage_Error=("Percentage_Error", "mean")
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

manufacturer_analysis.to_csv(
    REPORT_OUTPUT / "manufacturer_error_analysis.csv",
    index=False
)

print("\nTOP MANUFACTURERS BY MAE")
print("-" * 65)

print(
    manufacturer_analysis.head(15).round(2).to_string(index=False)
)

# ============================================================
# 7. TRAINING DISTRIBUTION BY MANUFACTURER
# ============================================================

print("\nAnalyzing manufacturer representation in training data...")

training_distribution = (
    train_makes.value_counts()
    .rename_axis("Manufacturer")
    .reset_index(name="Training_Cars")
)

test_distribution = (
    test_makes.value_counts()
    .rename_axis("Manufacturer")
    .reset_index(name="Test_Cars")
)

manufacturer_distribution = training_distribution.merge(
    test_distribution,
    on="Manufacturer",
    how="outer"
).fillna(0)

manufacturer_distribution["Training_Cars"] = (
    manufacturer_distribution["Training_Cars"].astype(int)
)

manufacturer_distribution["Test_Cars"] = (
    manufacturer_distribution["Test_Cars"].astype(int)
)

manufacturer_distribution["Total_Cars"] = (
    manufacturer_distribution["Training_Cars"]
    + manufacturer_distribution["Test_Cars"]
)

manufacturer_distribution["Training_Percentage"] = (
    manufacturer_distribution["Training_Cars"]
    / manufacturer_distribution["Total_Cars"].replace(0, np.nan)
) * 100

manufacturer_distribution = manufacturer_distribution.sort_values(
    "Training_Cars"
)

manufacturer_distribution.to_csv(
    REPORT_OUTPUT / "manufacturer_training_distribution.csv",
    index=False
)

print("\nMANUFACTURER TRAINING DISTRIBUTION")
print("-" * 65)

print(
    manufacturer_distribution.sort_values(
        "Training_Cars"
    ).to_string(index=False)
)

# ============================================================
# 8. PRICE SEGMENT ANALYSIS
# ============================================================

print("\nAnalyzing price segments...")

def classify_price(price):
    if price < 10000:
        return "Below 10K"
    elif price <= 20000:
        return "10K-20K"
    else:
        return "Above 20K"

results["Price_Segment"] = (
    results["Actual_Price"].apply(classify_price)
)

price_analysis = (
    results.groupby("Price_Segment")
    .agg(
        Records=("Actual_Price", "count"),
        Average_Actual_Price=("Actual_Price", "mean"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
        Mean_Residual=("Residual", "mean"),
        MAPE=("Percentage_Error", "mean")
    )
    .reindex(["Below 10K", "10K-20K", "Above 20K"])
    .dropna(how="all")
    .reset_index()
)

price_analysis.to_csv(
    REPORT_OUTPUT / "price_segment_analysis.csv",
    index=False
)

print("\nPRICE SEGMENT PERFORMANCE")
print("-" * 65)

print(price_analysis.round(2).to_string(index=False))

# ============================================================
# 9. UNDERPREDICTION VS OVERPREDICTION
# ============================================================

print("\nAnalyzing prediction direction...")

direction_summary = (
    results["Prediction_Direction"]
    .value_counts()
    .rename_axis("Prediction_Direction")
    .reset_index(name="Count")
)

direction_summary["Percentage"] = (
    direction_summary["Count"] / len(results) * 100
)

direction_summary.to_csv(
    REPORT_OUTPUT / "prediction_direction_summary.csv",
    index=False
)

print("\nPREDICTION DIRECTION")
print("-" * 65)

print(direction_summary.round(2).to_string(index=False))

# ============================================================
# 10. FIVE LARGEST PREDICTION ERRORS
# ============================================================

print("\nIdentifying largest prediction errors...")

largest_errors = results.sort_values(
    "Absolute_Error",
    ascending=False
).head(10)

largest_errors.to_csv(
    REPORT_OUTPUT / "largest_prediction_errors.csv",
    index=False
)

print("\nTOP 10 LARGEST ERRORS")
print("-" * 65)

print(largest_errors.round(2).to_string(index=False))

# ============================================================
# 11. VISUALIZATION: MANUFACTURER ERRORS
# ============================================================

print("\nGenerating manufacturer error chart...")

plot_data = manufacturer_analysis.head(10).sort_values("MAE")

plt.figure(figsize=(11, 7))

plt.barh(
    plot_data["Manufacturer"],
    plot_data["MAE"]
)

plt.xlabel("Mean Absolute Error")
plt.ylabel("Manufacturer")

plt.title("Top 10 Manufacturers by Prediction Error")

plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "manufacturer_error_analysis.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. VISUALIZATION: PRICE SEGMENT ERRORS
# ============================================================

print("Generating price segment chart...")

plt.figure(figsize=(9, 6))

plt.bar(
    price_analysis["Price_Segment"],
    price_analysis["MAE"]
)

plt.xlabel("Actual Price Segment")
plt.ylabel("Mean Absolute Error")

plt.title("Prediction Error Across Automobile Price Segments")

plt.tight_layout()

plt.savefig(
    REPORT_OUTPUT / "price_segment_analysis.png",
    dpi=300
)

plt.close()

# ============================================================
# 13. SAVE ANALYSIS SUMMARY
# ============================================================

summary_path = REPORT_OUTPUT / "module_5_4_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("MODULE 5.4: ERROR INVESTIGATION\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Total records: {len(df)}\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n\n")

    file.write("MODEL PERFORMANCE\n")
    file.write("-" * 40 + "\n")

    file.write(f"MAE: {mae:.2f}\n")
    file.write(f"RMSE: {rmse:.2f}\n")
    file.write(f"R2 Score: {r2:.4f}\n\n")

    file.write("PREDICTION DIRECTION\n")
    file.write("-" * 40 + "\n")

    file.write(direction_summary.to_string(index=False))
    file.write("\n\nPRICE SEGMENT ANALYSIS\n")
    file.write("-" * 40 + "\n")

    file.write(price_analysis.to_string(index=False))
    file.write("\n\nMANUFACTURER ANALYSIS\n")
    file.write("-" * 40 + "\n")

    file.write(manufacturer_analysis.to_string(index=False))
    file.write("\n\nLARGEST PREDICTION ERRORS\n")
    file.write("-" * 40 + "\n")

    file.write(largest_errors.to_string(index=False))

# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("MODULE 5.4 COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated reports:")

report_files = [
    "manufacturer_error_analysis.csv",
    "price_segment_analysis.csv",
    "manufacturer_training_distribution.csv",
    "largest_prediction_errors.csv",
    "prediction_direction_summary.csv",
    "manufacturer_error_analysis.png",
    "price_segment_analysis.png",
    "module_5_4_summary.txt"
]

for filename in report_files:
    print(f"Saved: {filename}")

print(f"\nReport directory: {REPORT_OUTPUT}")
