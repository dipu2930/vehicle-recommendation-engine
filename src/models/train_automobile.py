
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import randint, uniform

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    RandomizedSearchCV
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "automobile_clean.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

print("\nLoading automobile dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if "price" not in df.columns:
    raise ValueError("Target column 'price' is missing.")

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=["price"]).copy()

# Derived feature
if {"horsepower", "curb-weight"}.issubset(df.columns):
    horsepower = pd.to_numeric(df["horsepower"], errors="coerce")
    curb_weight = pd.to_numeric(df["curb-weight"], errors="coerce")

    df["power_to_weight_ratio"] = (
        horsepower / curb_weight.replace(0, np.nan)
    )

# Same feature groups used in the feature engineering module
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

# Keep only columns actually available in the dataset.
numeric_columns = [
    col for col in numeric_columns if col in df.columns
]

categorical_columns = [
    col for col in categorical_columns if col in df.columns
]

feature_columns = numeric_columns + categorical_columns

if not feature_columns:
    raise ValueError("No valid feature columns found.")

X = df[feature_columns].copy()
y = df["price"].copy()

# Convert numerical columns safely.
for col in numeric_columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print(f"Dataset records: {len(df)}")
print(f"Numerical features: {len(numeric_columns)}")
print(f"Categorical features: {len(categorical_columns)}")


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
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
# 4. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])


def create_model_pipeline(model):

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])


# --------------------------------------------------
# 5. CROSS-VALIDATION CONFIGURATION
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
# 6. DEFINE BASELINE MODELS
# --------------------------------------------------

print("\nEvaluating baseline models...")

baseline_models = {
    "Linear Regression": LinearRegression(),

    "Random Forest (Baseline)": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=1
    ),

    "Gradient Boosting (Baseline)": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []
trained_models = {}

for name, estimator in baseline_models.items():

    print(f"\nTraining {name}...")

    pipeline = create_model_pipeline(estimator)

    cv_rmse = calculate_cv_rmse(pipeline)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"CV RMSE: {cv_rmse:.2f}")
    print(f"Test MAE: {mae:.2f}")
    print(f"Test RMSE: {rmse:.2f}")
    print(f"Test R2: {r2:.4f}")


# --------------------------------------------------
# 7. RANDOM FOREST HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nStarting Random Forest tuning...")

rf_pipeline = create_model_pipeline(
    RandomForestRegressor(random_state=42, n_jobs=1)
)

rf_parameters = {
    "model__n_estimators": randint(200, 601),
    "model__max_depth": [None, 5, 8, 12, 16],
    "model__min_samples_split": randint(2, 11),
    "model__min_samples_leaf": randint(1, 5),
    "model__max_features": [1.0, "sqrt", "log2", 0.7]
}

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameters,
    n_iter=25,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

rf_search.fit(X_train, y_train)

rf_best = rf_search.best_estimator_

rf_predictions = rf_best.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_r2 = r2_score(y_test, rf_predictions)

trained_models["Random Forest (Tuned)"] = rf_best

results.append({
    "Model": "Random Forest (Tuned)",
    "CV_RMSE": -rf_search.best_score_,
    "MAE": rf_mae,
    "RMSE": rf_rmse,
    "R2": rf_r2
})

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)
print(f"Best CV RMSE: {-rf_search.best_score_:.2f}")


# --------------------------------------------------
# 8. GRADIENT BOOSTING HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nStarting Gradient Boosting tuning...")

gb_pipeline = create_model_pipeline(
    GradientBoostingRegressor(random_state=42)
)

gb_parameters = {
    "model__n_estimators": randint(100, 501),
    "model__learning_rate": uniform(0.01, 0.19),
    "model__max_depth": randint(2, 5),
    "model__min_samples_split": randint(2, 11),
    "model__min_samples_leaf": randint(1, 5),
    "model__subsample": uniform(0.7, 0.3),
    "model__max_features": [None, "sqrt", "log2"]
}

gb_search = RandomizedSearchCV(
    estimator=gb_pipeline,
    param_distributions=gb_parameters,
    n_iter=25,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

gb_search.fit(X_train, y_train)

gb_best = gb_search.best_estimator_

gb_predictions = gb_best.predict(X_test)

gb_mae = mean_absolute_error(y_test, gb_predictions)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_predictions))
gb_r2 = r2_score(y_test, gb_predictions)

trained_models["Gradient Boosting (Tuned)"] = gb_best

results.append({
    "Model": "Gradient Boosting (Tuned)",
    "CV_RMSE": -gb_search.best_score_,
    "MAE": gb_mae,
    "RMSE": gb_rmse,
    "R2": gb_r2
})

print("\nGradient Boosting Best Parameters:")
print(gb_search.best_params_)
print(f"Best CV RMSE: {-gb_search.best_score_:.2f}")


# --------------------------------------------------
# 9. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

comparison_path = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(comparison_path, index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 10. SAVE ALL TRAINED MODELS
# --------------------------------------------------

model_filenames = {
    "Linear Regression": "linear_regression_pipeline.joblib",
    "Random Forest (Baseline)": "random_forest_baseline_pipeline.joblib",
    "Gradient Boosting (Baseline)": "gradient_boosting_baseline_pipeline.joblib",
    "Random Forest (Tuned)": "random_forest_tuned_pipeline.joblib",
    "Gradient Boosting (Tuned)": "gradient_boosting_tuned_pipeline.joblib"
}

for name, pipeline in trained_models.items():

    filename = model_filenames[name]

    joblib.dump(
        pipeline,
        MODEL_DIR / filename
    )

    print(f"Saved: {filename}")


# --------------------------------------------------
# 11. SELECT AND SAVE BEST MODEL
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

best_model_path = MODEL_DIR / "best_automobile_price_model.joblib"

joblib.dump(best_model, best_model_path)

metadata = {
    "best_model": best_model_name,
    "target": "price",
    "features": feature_columns,
    "test_size": 0.20,
    "random_state": 42,
    "best_test_rmse": float(
        results_df.iloc[0]["RMSE"]
    ),
    "best_test_mae": float(
        results_df.iloc[0]["MAE"]
    ),
    "best_test_r2": float(
        results_df.iloc[0]["R2"]
    )
}

with open(MODEL_DIR / "best_model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print(f"\nBest Model: {best_model_name}")
print(f"Saved best model: {best_model_path}")


# --------------------------------------------------
# 12. FEATURE IMPORTANCE
# --------------------------------------------------

best_estimator = best_model.named_steps["model"]
best_preprocessor = best_model.named_steps["preprocessor"]

if hasattr(best_estimator, "feature_importances_"):

    feature_names = best_preprocessor.get_feature_names_out()

    importance_values = best_estimator.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(15).sort_values(
        by="Importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.title(f"Top 15 Feature Importances - {best_model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

else:
    print("\nBest model does not provide tree-based feature importance.")


# --------------------------------------------------
# 13. ACTUAL VS PREDICTED
# --------------------------------------------------

best_predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted - {best_model_name}")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. RESIDUAL ANALYSIS
# --------------------------------------------------

residuals = y_test - best_predictions

residual_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": best_predictions,
    "Residual": residuals
})

residual_df.to_csv(
    REPORT_DIR / "residuals.csv",
    index=False
)

plt.figure(figsize=(8, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.7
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
    REPORT_DIR / "residual_plot.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("AUTOMOBILE MODEL TRAINING COMPLETED")
print("=" * 55)

print(f"Best Model: {best_model_name}")
print(f"Test RMSE: {results_df.iloc[0]['RMSE']:.2f}")
print(f"Test MAE: {results_df.iloc[0]['MAE']:.2f}")
print(f"Test R2: {results_df.iloc[0]['R2']:.4f}")

print(f"\nModels saved in: {MODEL_DIR}")
print(f"Reports saved in: {REPORT_DIR}")

print("\nModule 5.2 completed successfully.")
