# Vehicle Recommendation Engine

An end-to-end Machine Learning project focused on automobile price prediction and personalized vehicle recommendations.

## Project Overview

The Vehicle Recommendation Engine is designed to help users make informed vehicle-purchasing decisions using machine learning.

The project currently focuses on developing a reliable automobile price prediction system, with a content-based vehicle recommendation engine planned as the next development phase.

## Current Development Status

**Completed:** Modules 1–5.9 — Data preparation, model development, evaluation, validation, and prediction interface.

**Upcoming:** Module 6 — Vehicle Recommendation Engine.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Git and GitHub

## Project Structure

```text
vehicle-recommendation-engine/
│
├── config/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── trained/
│   └── experiments/
│
├── notebooks/
├── reports/
├── src/
│   ├── data/
│   ├── features/
│   └── models/
│
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Pipeline

### Phase 1: Data Preparation

- Automobile dataset acquisition.
- Data cleaning and preprocessing.
- Missing-value handling.
- Numerical and categorical feature identification.
- Feature engineering.

### Phase 2: Model Development

Implemented and evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor
- HistGradientBoosting Regressor

### Phase 3: Model Optimization

- RandomizedSearchCV
- Five-fold cross-validation
- Hyperparameter optimization
- Pipeline-based preprocessing
- Model comparison

### Phase 4: Model Explainability

- Feature importance analysis
- Permutation importance
- Actual versus predicted analysis
- Residual distribution
- Prediction error investigation
- Manufacturer-wise error analysis
- Price-segment error analysis

### Phase 5: Advanced Validation

- Repeated K-Fold validation
- Nested cross-validation
- Baseline versus tuned model comparison
- Final candidate training
- Model registry
- Production prediction interface

## Model Performance

The original Gradient Boosting model remains the production champion.

| Model | Test MAE | Test RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting Baseline | 1595.56 | 2505.44 | 0.9487 |
| Gradient Boosting Tuned | 1613.60 | 2563.15 | 0.9463 |
| Random Forest Tuned | 1843.31 | 2837.12 | 0.9342 |
| HistGradientBoosting | 1687.53 | 2751.67 | 0.9381 |
| Extra Trees | 1814.55 | 2950.68 | 0.9288 |
| Linear Regression | 1917.56 | 2992.58 | 0.9268 |

*Metrics are from the original 80/20 train-test evaluation. The dataset contains 201 usable automobile records.*

### Nested Cross-Validation

| Model | Aggregated OOF RMSE | Aggregated OOF R² |
|---|---:|---:|
| Original Gradient Boosting | 2232.61 | 0.9207 |
| Nested Tuned Gradient Boosting | 2149.91 | 0.9264 |

The tuned model performed better in the nested evaluation, but the original champion has been retained rather than automatically promoted.

## Model Explainability

The most influential features in the original model include:

1. Curb weight
2. Engine size
3. Horsepower
4. Highway MPG
5. City MPG
6. Vehicle width
7. Vehicle length

Feature importance indicates model reliance, not causation.

## Production Prediction Interface

The project includes an `AutomobilePricePredictor` interface that:

- Loads the saved champion model.
- Validates vehicle input features.
- Performs feature engineering.
- Generates automobile price predictions.
- Records prediction history.

The current prediction output uses the label **dataset price units**. Currency conversion and currency identification have not yet been verified.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd vehicle-recommendation-engine
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Prediction Interface

From the project root:

```bash
python -m src.models.predict_automobile
```

## Future Development: Module 6

The next phase focuses on building a personalized vehicle recommendation engine.

Planned components:

- Recommendation dataset preparation
- User preference engineering
- Content-based recommendation
- Similarity scoring and ranking
- Price-aware recommendations
- Recommendation evaluation
- Recommendation API

## Current Limitations

- The current automobile dataset is relatively small.
- Model performance should be validated on a larger and more diverse vehicle dataset.
- Dataset price units and currency require verification before displaying localized prices.
- Recommendation functionality is still under development.

## Project Goal

Build an end-to-end intelligent vehicle recommendation platform that combines machine learning, price estimation, and personalized recommendations to improve vehicle discovery and purchasing decisions.

---

**Project Status:** Price Prediction Pipeline Completed — Recommendation Engine Upcoming.
