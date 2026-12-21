# Vehicle Recommendation Engine
## Recommendation System Documentation — Module 6.10

**Project:** Vehicle Recommendation Engine  
**Module:** 6.10 — Recommendation System Documentation  
**Status:** Modules 6.1–6.9 completed  
**Dataset:** UCI Automobile Dataset  
**Implementation:** Python, Pandas, NumPy, Scikit-learn

---

## 1. Project Overview

The Vehicle Recommendation Engine is a machine-learning-based recommendation system designed to suggest vehicles according to user preferences and requirements.

The system uses vehicle specifications, user-defined constraints, content-based similarity, preference matching, and ranking algorithms to generate personalized recommendations.

The recommendation system considers:

- Vehicle manufacturer
- Fuel type
- Body style
- Budget range
- Engine size
- Horsepower
- Fuel efficiency
- Number of doors
- Number of cylinders
- Drive-wheel configuration

The main objective is to recommend vehicles that satisfy the user's essential requirements while ranking the remaining vehicles according to their suitability.

## 2. Dataset Description

The recommendation catalogue is generated from the UCI Automobile Dataset.

**Source file:**

`data/processed/automobile_clean.csv`

**Recommendation catalogue:**

`data/processed/recommendations/automobile_recommendation_catalog.csv`

### Dataset characteristics

| Attribute | Value |
|---|---:|
| Original records | 205 |
| Records with valid prices | 201 |
| Records excluded | 4 |
| Manufacturers | 22 |
| Recommendation catalogue features | 32 |

The original dataset contains numerical and categorical vehicle attributes.

The recommendation preparation process creates additional features:

- `power_to_weight_ratio`
- `average_mpg`
- `highway_mpg_advantage`
- `engine_size_category`

The original dataset is preserved. Recommendation-specific processing is performed separately.

**Price limitation:** The original dataset's price currency is not verified. Therefore, the system treats price as a dataset value and does not assume it represents INR, USD, or another currency.

## 3. System Architecture

The recommendation system follows a modular architecture.

### Main processing workflow

1. Load the prepared vehicle catalogue.
2. Collect and validate user preferences.
3. Separate hard constraints from soft preferences.
4. Generate vehicle feature representations.
5. Calculate content-based similarity.
6. Apply hard constraints.
7. Calculate preference matching scores.
8. Combine scores and rank vehicles.
9. Generate explanations.
10. Evaluate recommendation quality.
11. Display and save recommendations.

### Architecture diagram

```text
             Automobile Dataset
                     |
                     v
          Recommendation Data
               Preparation
                     |
                     v
          Vehicle Recommendation
                 Catalogue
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
           Recommendation Engine
                     |
              +------+------+
              |             |
              v             v
       Interactive UI   Evaluation
              |             |
              v             v
       User Results     Metrics/Reports
```

## 4. Module Descriptions

### Module 6.1 — Recommendation Data Preparation

**File:** `src/recommendations/prepare_recommendation_data.py`

Responsibilities:

- Load the cleaned automobile dataset.
- Remove records with invalid or missing prices from the recommendation catalogue.
- Generate unique vehicle identifiers.
- Create additional recommendation features.
- Validate the prepared catalogue.
- Save the recommendation catalogue and preparation summary.

Outputs:

- `data/processed/recommendations/automobile_recommendation_catalog.csv`
- `reports/recommendations/module_6_1_summary.json`

### Module 6.2 — User Preference Engineering

**File:** `src/recommendations/preference_engineering.py`

The `PreferenceEngine` class processes and validates user preferences.

Supported categorical preferences:

- Make
- Fuel type
- Body style
- Drive wheels
- Number of doors
- Number of cylinders
- Engine size category

Supported numerical preferences:

- Minimum and maximum budget
- Minimum and maximum engine size
- Minimum and maximum horsepower
- Minimum and maximum average MPG

The module separates preferences into:

**Hard constraints:** Requirements that a vehicle must satisfy.

**Soft preferences:** Desirable characteristics used to calculate recommendation suitability.

### Module 6.3 — Content-Based Recommendation

**File:** `src/recommendations/content_based_recommender.py`

This module implements content-based vehicle recommendation.

It uses:

- `ColumnTransformer`
- `OneHotEncoder`
- `StandardScaler`
- Cosine similarity

Categorical and numerical vehicle attributes are transformed into a numerical feature representation.

The generated feature matrix has the following dimensions:

**201 vehicles × 79 features**

The module supports:

- Finding vehicles similar to a reference vehicle.
- Generating recommendations based on user preferences.

### Module 6.4 — Similarity Scoring and Ranking

**File:** `src/recommendations/similarity_ranking.py`

The `SimilarityRanker` class combines hard filtering, preference matching, and content-based similarity.

The ranking process:

1. Filters vehicles using hard constraints.
2. Calculates soft preference matching.
3. Calculates content similarity.
4. Combines the scores using configurable weights.
5. Sorts vehicles by final recommendation score.

The ranking interface supports configurable parameters:

- `top_n`
- `content_weight`
- `preference_weight`
- `custom_weights`

The final ranking prioritizes vehicles that satisfy user requirements and have stronger overall similarity.

### Module 6.5 — Recommendation Explanation

**File:** `src/recommendations/recommendation_explainer.py`

The explanation module provides understandable reasons behind recommendations.

It identifies:

- Hard constraint matches.
- Soft preference matches.
- Soft preference mismatches.
- Recommendation score breakdown.

Outputs:

- `reports/recommendations/module_6_5_recommendation_explanations.csv`
- `reports/recommendations/module_6_5_recommendation_explanations.json`

This improves transparency by helping users understand why a vehicle was recommended.

### Module 6.6 — Recommendation Evaluation

**File:** `src/recommendations/evaluate_recommendations.py`

This module evaluates recommendation quality using three sample user profiles.

Evaluation metrics include:

- Precision at K
- Recall at K
- Hit Rate
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)
- Recommendation diversity
- Catalogue coverage
- Manufacturer coverage

A graded relevance scale from 0 to 4 is used.

The binary relevance threshold is 2, while NDCG uses graded relevance values.

**Important evaluation limitation:** The relevance labels are generated from preference matching rules. They are synthetic proxy labels, not actual user feedback or evidence of real-world user satisfaction. The evaluation results should therefore be interpreted as preliminary system validation.

Outputs:

- `reports/recommendations/module_6_6_graded_evaluation_results.csv`
- `reports/recommendations/module_6_6_graded_evaluation_summary.json`

### Module 6.7 — Recommendation Engine Integration

**File:** `src/recommendations/recommendation_engine.py`

This module integrates the main recommendation components:

- `PreferenceEngine`
- `SimilarityRanker`
- `RecommendationExplainer`

The main operations include:

- Creating user profiles.
- Ranking suitable vehicles.
- Generating recommendation explanations.
- Producing complete recommendation results.
- Saving recommendations in CSV and JSON formats.

The main method is:

`generate_recommendations()`

It accepts hard constraints, soft preferences, user ID, result count, and ranking weights.

Outputs:

- `reports/recommendations/module_6_7_recommendations.csv`
- `reports/recommendations/module_6_7_recommendations.json`

### Module 6.8 — Interactive Recommendation Interface

**File:** `src/recommendations/recommendation_interface.py`

This module provides an interactive terminal interface.

Users can enter:

- Maximum and minimum budget.
- Fuel type.
- Preferred manufacturer.
- Preferred body style.
- Minimum average MPG.
- Minimum horsepower.
- Number of recommendations.

The interface passes the preferences to the integrated recommendation engine and displays the generated recommendations and explanations.

### Module 6.9 — Recommendation System Testing

**File:** `src/recommendations/test_recommendation_engine.py`

This module validates the recommendation engine through automated unit tests.

The test suite contains 11 tests:

1. Valid preference combination.
2. Invalid `top_n`.
3. No matching vehicles.
4. Missing optional preferences.
5. Ranking consistency.
6. Recommendation output integrity.
7. Hard constraint satisfaction.
8. Duplicate recommendation prevention.
9. Rank order validation.
10. Invalid custom weights.
11. Unsupported custom weight field.

**Latest test result:**

| Test result | Count |
|---|---:|
| Total tests | 11 |
| Passed | 11 |
| Failed | 0 |
| Errors | 0 |

The test suite completed successfully.

## 5. Recommendation Scoring

The ranking system combines content similarity and preference matching.

The general scoring structure is:

\[
S = w_c C + w_p P
\]

Where:

- \(S\) = Final recommendation score
- \(C\) = Content-based similarity score
- \(P\) = Preference matching score
- \(w_c\) = Content similarity weight
- \(w_p\) = Preference matching weight

The default weights are:

\[
w_c = 0.5,\quad w_p = 0.5
\]

The weights can be adjusted through the ranking engine.

Hard constraints are applied before ranking, ensuring that vehicles failing mandatory requirements are excluded.

## 6. How to Run the System

Run all commands from the project root:

`D:\vehicle-recommendation-engine`

### Step 1 — Activate the virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 2 — Run the interactive recommendation interface

```powershell
python -m src.recommendations.recommendation_interface
```

### Step 3 — Run the automated test suite

```powershell
python -m src.recommendations.test_recommendation_engine
```

Expected successful test output:

```text
Ran 11 tests

OK
```

## 7. Project Directory Structure

The relevant recommendation system files are organized as follows:

```text
vehicle-recommendation-engine/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── automobile_clean.csv
│       └── recommendations/
│           └── automobile_recommendation_catalog.csv
│
├── models/
│   └── trained/
│
├── reports/
│   └── recommendations/
│       ├── module_6_1_summary.json
│       ├── module_6_4_ranked_recommendations.csv
│       ├── module_6_5_recommendation_explanations.csv
│       ├── module_6_5_recommendation_explanations.json
│       ├── module_6_6_graded_evaluation_results.csv
│       ├── module_6_6_graded_evaluation_summary.json
│       ├── module_6_7_recommendations.csv
│       └── module_6_7_recommendations.json
│
├── src/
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
└── docs/
    └── recommendation_system.md
```

## 8. Current System Limitations

The current implementation has the following limitations:

1. The recommendation catalogue is based on the UCI Automobile Dataset and does not represent a complete real-world vehicle marketplace.
2. The dataset price currency is unverified.
3. Synthetic relevance labels are used for preliminary evaluation instead of real user feedback.
4. Recommendation quality depends on the availability and accuracy of dataset features.
5. The system does not currently incorporate live vehicle prices, availability, or dealership information.
6. The system does not yet use collaborative filtering based on historical user interactions.
7. The current recommendation interface is terminal-based rather than a production web application.

These limitations provide opportunities for future improvements.

## 9. Future Improvements

Potential future enhancements include:

- Integrating verified real-world vehicle datasets.
- Adding collaborative filtering.
- Collecting real user feedback.
- Developing a web-based recommendation interface.
- Adding user authentication and saved preference profiles.
- Implementing recommendation history.
- Integrating live vehicle listings and prices.
- Improving recommendation evaluation using real interaction data.
- Deploying the system as a scalable API.

## 10. Conclusion

The Vehicle Recommendation Engine implements a modular, content-based recommendation pipeline.

It supports user preference validation, vehicle filtering, similarity calculation, ranking, recommendation explanations, evaluation, and interactive usage.

Modules 6.1 through 6.9 have been implemented and tested. The automated test suite successfully passed all 11 tests.

Module 6.10 documents the system architecture, implementation, evaluation methodology, execution instructions, limitations, and future development opportunities.

The project provides a foundation for developing a more advanced and practical vehicle recommendation platform.

---

**End of Recommendation System Documentation**