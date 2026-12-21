# Vehicle Recommendation Engine

An end-to-end Machine Learning project combining automobile price prediction with personalized, content-based vehicle recommendations.

## Project Overview

The Vehicle Recommendation Engine is designed to help users make informed vehicle-purchasing decisions using machine learning.

The project combines two major components:

1. **Automobile Price Prediction:** Predicts vehicle prices using machine learning regression models.
2. **Personalized Vehicle Recommendation:** Recommends suitable vehicles based on user preferences, vehicle specifications, budget constraints, and content similarity.

The system follows a modular architecture covering data preparation, feature engineering, model development, evaluation, recommendation ranking, explainability, and testing.

## Current Development Status

| Phase | Status |
|---|---|
| Modules 1–5: Automobile Price Prediction | Completed |
| Modules 5.1–5.9: Advanced Model Validation | Completed |
| Modules 6.1–6.10: Vehicle Recommendation Engine | Completed |
| Module 7: Recommendation System Deployment | Upcoming |

**Current achievement:** The recommendation engine has successfully passed all 11 automated tests.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- SciPy
- Cosine Similarity
- Git and GitHub

## Project Structure

```text
vehicle-recommendation-engine/
│
├── config/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── recommendations/
│       │   └── automobile_recommendation_catalog.csv
│       └── automobile_clean.csv
│
├── models/
│   ├── trained/
│   └── experiments/
│
├── notebooks/
│
├── reports/
│   ├── model_evaluation/
│   └── recommendations/
│
├── docs/
│   └── recommendation_system.md
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── recommendations/
│       ├── __init__.py
│       ├── prepare_recommendation_data.py
│       ├── preference_engineering.py
│       ├── content_based_recommender.py
│       ├── similarity_ranking.py
│       ├── recommendation_explainer.py
│       ├── evaluate_recommendations.py
│       ├── recommendation_engine.py
│       ├── recommendation_interface.py
│       └── test_recommendation_engine.py
│
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Part 1: Automobile Price Prediction

### Machine Learning Pipeline

#### Phase 1: Data Preparation

- Automobile dataset acquisition.
- Data cleaning and preprocessing.
- Missing-value handling.
- Numerical and categorical feature identification.
- Feature engineering.

#### Phase 2: Model Development

Implemented and evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor
- HistGradientBoosting Regressor

#### Phase 3: Model Optimization

- RandomizedSearchCV
- Five-fold cross-validation
- Hyperparameter optimization
- Pipeline-based preprocessing
- Model comparison

#### Phase 4: Model Explainability

- Feature importance analysis
- Permutation importance
- Actual versus predicted analysis
- Residual distribution
- Prediction error investigation
- Manufacturer-wise error analysis
- Price-segment error analysis

#### Phase 5: Advanced Validation

- Repeated K-Fold validation
- Nested cross-validation
- Baseline versus tuned model comparison
- Final candidate training
- Model registry
- Production prediction interface

### Model Performance

The original Gradient Boosting model remains the production champion.

| Model | Test MAE | Test RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting Baseline | 1595.56 | 2505.44 | 0.9487 |
| Gradient Boosting Tuned | 1613.60 | 2563.15 | 0.9463 |
| Random Forest Tuned | 1843.31 | 2837.12 | 0.9342 |
| HistGradientBoosting | 1687.53 | 2751.67 | 0.9381 |
| Extra Trees | 1814.55 | 2950.68 | 0.9288 |
| Linear Regression | 1917.56 | 2992.58 | 0.9268 |

*Metrics are from the original 80/20 train-test evaluation using 201 usable automobile records.*

### Nested Cross-Validation

| Model | Aggregated OOF RMSE | Aggregated OOF R² |
|---|---:|---:|
| Original Gradient Boosting | 2232.61 | 0.9207 |
| Nested Tuned Gradient Boosting | 2149.91 | 0.9264 |

The tuned model performed better in the nested evaluation, but the original champion was retained rather than automatically promoted.

### Model Explainability

The most influential features in the original model include:

1. Curb weight
2. Engine size
3. Horsepower
4. Highway MPG
5. City MPG
6. Vehicle width
7. Vehicle length

Feature importance indicates model reliance, not causation.

### Production Prediction Interface

The project includes an `AutomobilePricePredictor` interface that:

- Loads the saved champion model.
- Validates vehicle input features.
- Performs feature engineering.
- Generates automobile price predictions.
- Records prediction history.

The prediction output uses **dataset price units** because the original dataset currency has not been verified.

---

## Part 2: Personalized Vehicle Recommendation Engine

**Status: Completed — Modules 6.1–6.10**

The recommendation engine uses content-based filtering, user preference matching, hard constraints, and similarity-based ranking to generate personalized vehicle recommendations.

### Recommendation System Architecture

```text
          Automobile Dataset
                  |
                  v
       Recommendation Data
            Preparation
                  |
                  v
        Vehicle Catalogue
                  |
                  v
       Preference Engineering
                  |
                  v
      Content-Based Recommender
                  |
                  v
       Similarity Scoring
           and Ranking
                  |
                  v
       Recommendation Explainer
                  |
                  v
       Integrated Recommendation
               Engine
                  |
           +------+------+
           |             |
           v             v
     Interactive UI   Evaluation
           |             |
           v             v
      User Results    Reports
```

### Implemented Modules

| Module | Component | Status |
|---|---|---|
| 6.1 | Recommendation Data Preparation | Completed |
| 6.2 | User Preference Engineering | Completed |
| 6.3 | Content-Based Recommendation | Completed |
| 6.4 | Similarity Scoring and Ranking | Completed |
| 6.5 | Recommendation Explanation | Completed |
| 6.6 | Recommendation Evaluation | Completed |
| 6.7 | Recommendation Engine Integration | Completed |
| 6.8 | Interactive Recommendation Interface | Completed |
| 6.9 | Recommendation System Testing | Completed |
| 6.10 | Recommendation System Documentation | Completed |

### 1. Recommendation Data Preparation

- Prepared a separate vehicle recommendation catalogue.
- Generated unique vehicle identifiers.
- Processed 201 vehicles with valid prices.
- Identified 22 manufacturers.
- Created additional recommendation features:
  - Power-to-weight ratio
  - Average MPG
  - Highway MPG advantage
  - Engine size category

The original automobile dataset remains unchanged.

### 2. User Preference Engineering

The system supports categorical and numerical preferences.

**Categorical preferences:**

- Manufacturer
- Fuel type
- Body style
- Drive wheels
- Number of doors
- Number of cylinders
- Engine size category

**Numerical preferences:**

- Minimum and maximum budget
- Engine size range
- Horsepower range
- Average MPG range

Preferences are divided into:

- **Hard constraints:** Mandatory requirements used to filter vehicles.
- **Soft preferences:** Desirable characteristics used for recommendation scoring.

### 3. Content-Based Recommendation

Implemented using:

- ColumnTransformer
- OneHotEncoder
- StandardScaler
- Cosine Similarity

The generated vehicle feature matrix contains:

- 201 vehicles
- 79 transformed features

The system can recommend vehicles similar to a selected reference vehicle or based on user preferences.

### 4. Similarity Scoring and Ranking

The ranking engine combines content similarity and preference matching.

General scoring formula:

\[
S = w_c C + w_p P
\]

Where:

- \(S\): Final recommendation score
- \(C\): Content similarity score
- \(P\): Preference matching score
- \(w_c\): Content similarity weight
- \(w_p\): Preference matching weight

Default weights:

\[
w_c = 0.5,\quad w_p = 0.5
\]

Hard constraints are applied before ranking.

### 5. Recommendation Explainability

Each recommendation can include:

- Hard constraint matches
- Soft preference matches
- Soft preference mismatches
- Score breakdown

This makes the recommendation process more transparent and understandable.

### 6. Recommendation Evaluation

The system evaluates recommendations using:

- Precision@K
- Recall@K
- Hit Rate
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)
- Recommendation Diversity
- Catalogue Coverage
- Manufacturer Coverage

A graded relevance scale from 0 to 4 is used.

**Evaluation limitation:** The current evaluation uses synthetic preference-based relevance labels rather than actual user interaction or satisfaction data. These results are preliminary proxy measurements.

### 7. Recommendation Engine Integration

The integrated engine connects:

- PreferenceEngine
- SimilarityRanker
- RecommendationExplainer

It supports user profile creation, recommendation generation, ranking, explanations, and CSV/JSON output.

### 8. Interactive Recommendation Interface

The terminal interface accepts user inputs for:

- Budget
- Fuel type
- Manufacturer
- Body style
- Average MPG
- Horsepower
- Number of recommendations

It generates and displays personalized vehicle recommendations.

### 9. Automated Testing

The recommendation engine has successfully passed all 11 automated unit tests.

| Test Category | Result |
|---|---:|
| Total tests | 11 |
| Passed | 11 |
| Failed | 0 |
| Errors | 0 |

Tests cover preference validation, ranking consistency, hard constraints, duplicate prevention, output integrity, and custom weight validation.

### 10. Documentation

Detailed technical documentation is available at:

`docs/recommendation_system.md`

It covers system architecture, modules, algorithms, execution instructions, evaluation methodology, limitations, and future improvements.

---

## Installation

Clone the repository:

```powershell
git clone https://github.com/dipu2930/vehicle-recommendation-engine.git
cd vehicle-recommendation-engine
```

Create a virtual environment:

```powershell
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Running the Project

### Automobile Price Prediction

```powershell
python -m src.models.predict_automobile
```

### Vehicle Recommendation Interface

```powershell
python -m src.recommendations.recommendation_interface
```

### Run Recommendation System Tests

```powershell
python -m src.recommendations.test_recommendation_engine
```

Expected test result:

```text
Ran 11 tests

OK
```

## Current Limitations

- The current automobile dataset is relatively small.
- Model performance should be validated on larger and more diverse vehicle datasets.
- Dataset price currency is unverified.
- Recommendation evaluation currently uses synthetic relevance labels.
- Live vehicle prices and dealership availability are not integrated.
- Collaborative filtering based on real user interactions is not implemented.
- The recommendation interface is currently terminal-based.
- Production deployment and API integration are upcoming.

## Future Development

### Module 7 — Recommendation System Deployment

Planned development includes:

- Backend API development.
- Recommendation service integration.
- Web-based user interface.
- API request validation.
- User preference management.
- Production deployment.
- Performance and integration testing.

Additional future improvements:

- Real-world vehicle dataset integration.
- Collaborative filtering.
- Real user feedback collection.
- Recommendation history.
- Live vehicle listings and verified prices.
- Scalable recommendation infrastructure.

## Project Goal

Build an end-to-end intelligent vehicle recommendation platform that combines machine learning-based price prediction with personalized vehicle recommendations.

The long-term objective is to help users discover suitable vehicles through intelligent filtering, similarity-based ranking, transparent recommendations, and reliable price estimation.

---

**Project Status:** Automobile Price Prediction Completed | Vehicle Recommendation Engine Completed | Deployment Phase Upcoming.
