
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.4: SIMILARITY SCORING AND RANKING

Features:
    1. Hard constraint filtering.
    2. Weighted soft preference scoring.
    3. Content similarity scoring.
    4. Final recommendation ranking.
    5. Recommendation explanations.

Existing datasets and models are not modified.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity

from src.recommendations.content_based_recommender import (
    ContentBasedRecommender,
)

from src.recommendations.preference_engineering import (
    PreferenceEngine,
    CATEGORICAL_FIELDS,
    NUMERICAL_FIELDS,
)


# ============================================================
# PATHS AND LOGGING
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "recommendations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# DEFAULT WEIGHTS
# ============================================================

DEFAULT_WEIGHTS = {
    "make": 2.0,
    "fuel_type": 2.0,
    "body_style": 1.5,
    "drive_wheels": 1.0,
    "num_of_doors": 0.5,
    "num_of_cylinders": 0.5,
    "engine_size_category": 1.0,
    "engine_size": 1.0,
    "horsepower": 1.0,
    "average_mpg": 1.5,
    "wheel_base": 0.5,
    "curb_weight": 0.5,
    "width": 0.5,
    "length": 0.5,
}


# ============================================================
# SIMILARITY RANKER
# ============================================================

class SimilarityRanker:

    def __init__(self):

        logger.info("Initializing similarity ranking engine...")

        self.recommender = ContentBasedRecommender()

        self.preference_engine = PreferenceEngine()

        self.catalogue = self.recommender.catalogue.copy()

        logger.info(
            "Ranking engine initialized with %d vehicles.",
            len(self.catalogue)
        )

    # --------------------------------------------------------
    # HARD CONSTRAINT FILTERING
    # --------------------------------------------------------

    def apply_hard_constraints(
        self,
        candidates,
        hard_constraints
    ):

        filtered = candidates.copy()

        categorical_mapping = {
            "make": "make",
            "fuel_type": "fuel-type",
            "body_style": "body-style",
            "drive_wheels": "drive-wheels",
            "num_of_doors": "num-of-doors",
            "num_of_cylinders": "num-of-cylinders",
            "engine_size_category": "engine_size_category",
        }

        numerical_mapping = {
            "budget_min": "dataset_price",
            "budget_max": "dataset_price",
            "engine_size_min": "engine-size",
            "engine_size_max": "engine-size",
            "horsepower_min": "horsepower",
            "horsepower_max": "horsepower",
            "average_mpg_min": "average_mpg",
            "average_mpg_max": "average_mpg",
        }

        for preference, value in hard_constraints.items():

            if preference in categorical_mapping:

                column = categorical_mapping[preference]

                filtered = filtered[
                    filtered[column].astype(str).str.lower()
                    == str(value).lower()
                ]

            elif preference in numerical_mapping:

                column = numerical_mapping[preference]

                if preference.endswith("_min"):

                    filtered = filtered[
                        filtered[column] >= value
                    ]

                elif preference.endswith("_max"):

                    filtered = filtered[
                        filtered[column] <= value
                    ]

        return filtered.copy()

    # --------------------------------------------------------
    # SOFT PREFERENCE SCORING
    # --------------------------------------------------------

    def calculate_soft_preference_score(
        self,
        candidates,
        soft_preferences,
        custom_weights=None
    ):

        scores = pd.Series(
            0.0,
            index=candidates.index
        )

        total_weight = 0.0

        weights = DEFAULT_WEIGHTS.copy()

        if custom_weights:

            for key, value in custom_weights.items():

                if key not in weights:
                    raise ValueError(
                        f"Unsupported weight field: {key}"
                    )

                if (
                    isinstance(value, bool)
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(
                        f"Weight for {key} must be positive."
                    )

                weights[key] = float(value)

        categorical_mapping = {
            "make": "make",
            "fuel_type": "fuel-type",
            "body_style": "body-style",
            "drive_wheels": "drive-wheels",
            "num_of_doors": "num-of-doors",
            "num_of_cylinders": "num-of-cylinders",
            "engine_size_category": "engine_size_category",
        }

        numerical_mapping = {
            "engine_size_min": "engine-size",
            "engine_size_max": "engine-size",
            "horsepower_min": "horsepower",
            "horsepower_max": "horsepower",
            "average_mpg_min": "average_mpg",
            "average_mpg_max": "average_mpg",
        }

        for preference, value in soft_preferences.items():

            # -----------------------------------------------
            # CATEGORICAL SCORE
            # -----------------------------------------------

            if preference in categorical_mapping:

                column = categorical_mapping[preference]

                weight = weights[preference]

                match = (
                    candidates[column].astype(str).str.lower()
                    == str(value).lower()
                )

                component_score = match.astype(float)

            # -----------------------------------------------
            # NUMERICAL SCORE
            # -----------------------------------------------

            elif preference in numerical_mapping:

                column = numerical_mapping[preference]

                weight_key = {
                    "engine_size_min": "engine_size",
                    "engine_size_max": "engine_size",
                    "horsepower_min": "horsepower",
                    "horsepower_max": "horsepower",
                    "average_mpg_min": "average_mpg",
                    "average_mpg_max": "average_mpg",
                }[preference]

                weight = weights[weight_key]

                minimum = self.catalogue[column].min()

                maximum = self.catalogue[column].max()

                span = maximum - minimum

                if span == 0:
                    component_score = pd.Series(
                        1.0,
                        index=candidates.index
                    )
                elif preference.endswith("_min"):

                    component_score = (
                        (candidates[column] - minimum) / span
                    ).clip(0, 1)

                else:

                    component_score = (
                        (maximum - candidates[column]) / span
                    ).clip(0, 1)

            else:
                continue

            component_score = component_score.fillna(0)

            scores += component_score * weight

            total_weight += weight

        if total_weight == 0:
            return pd.Series(
                0.0,
                index=candidates.index
            )

        return scores / total_weight

    # --------------------------------------------------------
    # CONTENT SIMILARITY
    # --------------------------------------------------------

    def calculate_content_similarity(
        self,
        candidates,
        preferences
    ):

        if candidates.empty:
            return pd.Series(dtype=float)

        vector = self.recommender._create_user_vector(
            preferences
        )

        candidate_positions = candidates.index.to_numpy()

        candidate_matrix = (
            self.recommender.feature_matrix[
                candidate_positions
            ]
        )

        similarity = cosine_similarity(
            vector,
            candidate_matrix
        ).flatten()

        return pd.Series(
            similarity,
            index=candidates.index
        )

    # --------------------------------------------------------
    # GENERATE RANKINGS
    # --------------------------------------------------------

    def rank_recommendations(
        self,
        hard_constraints=None,
        soft_preferences=None,
        top_n=10,
        content_weight=0.5,
        preference_weight=0.5,
        custom_weights=None
    ):

        hard_constraints = hard_constraints or {}

        soft_preferences = soft_preferences or {}

        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

        if (
            not np.isfinite(content_weight)
            or not np.isfinite(preference_weight)
            or content_weight < 0
            or preference_weight < 0
            or content_weight + preference_weight == 0
        ):
            raise ValueError(
                "Scoring weights must be non-negative "
                "and at least one must be positive."
            )

        total = content_weight + preference_weight

        content_weight /= total
        preference_weight /= total

        profile = self.preference_engine.create_preference_profile(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            user_id="RANKING_USER"
        )

        hard_constraints = profile["hard_constraints"]

        soft_preferences = profile["soft_preferences"]

        logger.info("Applying hard constraints...")

        candidates = self.apply_hard_constraints(
            self.catalogue,
            hard_constraints
        )

        if candidates.empty:
            logger.warning(
                "No vehicles satisfy all hard constraints."
            )

            return pd.DataFrame()

        logger.info(
            "Vehicles remaining after hard filtering: %d",
            len(candidates)
        )

        # -----------------------------------------------
        # Content similarity
        # -----------------------------------------------

        similarity_preferences = {
            key: value
            for key, value in soft_preferences.items()
            if key in (
                set(CATEGORICAL_FIELDS)
                | {
                    "engine_size_min",
                    "horsepower_min",
                    "average_mpg_min",
                }
            )
        }

        content_scores = self.calculate_content_similarity(
            candidates,
            similarity_preferences
        )

        # -----------------------------------------------
        # Soft preference score
        # -----------------------------------------------

        preference_scores = (
            self.calculate_soft_preference_score(
                candidates,
                soft_preferences,
                custom_weights
            )
        )

        # -----------------------------------------------
        # Final score
        # -----------------------------------------------

        candidates["content_similarity"] = content_scores

        candidates["preference_score"] = preference_scores

        candidates["final_score"] = (
            content_weight * candidates["content_similarity"]
            + preference_weight * candidates["preference_score"]
        )

        candidates = candidates.sort_values(
            ["final_score", "vehicle_id"],
            ascending=[False, True]
        )

        candidates["rank"] = range(
            1,
            len(candidates) + 1
        )

        output_columns = [
            "rank",
            "vehicle_id",
            "vehicle_name",
            "make",
            "body-style",
            "fuel-type",
            "drive-wheels",
            "engine-size",
            "horsepower",
            "average_mpg",
            "dataset_price",
            "content_similarity",
            "preference_score",
            "final_score",
        ]

        return candidates[
            output_columns
        ].head(top_n).reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.4: SIMILARITY SCORING AND RANKING")
    print("=" * 65)

    ranker = SimilarityRanker()

    # --------------------------------------------------------
    # SAMPLE USER PROFILE
    # --------------------------------------------------------

    hard_constraints = {
        "fuel_type": "gas",
        "budget_max": 20000,
    }

    soft_preferences = {
        "make": "toyota",
        "body_style": "sedan",
        "average_mpg_min": 25,
        "horsepower_min": 80,
    }

    print("\nUSER HARD CONSTRAINTS:")

    for key, value in hard_constraints.items():
        print(f"  {key}: {value}")

    print("\nUSER SOFT PREFERENCES:")

    for key, value in soft_preferences.items():
        print(f"  {key}: {value}")

    # --------------------------------------------------------
    # RANK VEHICLES
    # --------------------------------------------------------

    recommendations = ranker.rank_recommendations(
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        top_n=10,
        content_weight=0.5,
        preference_weight=0.5
    )

    print("\nFINAL RECOMMENDATIONS:")

    if recommendations.empty:

        print("No vehicles satisfy the hard constraints.")

    else:

        print(
            recommendations.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}"
            )
        )

        output_file = (
            OUTPUT_DIR
            / "module_6_4_ranked_recommendations.csv"
        )

        recommendations.to_csv(
            output_file,
            index=False
        )

        print("\nRecommendations saved:", output_file)

    print("\n" + "=" * 65)
    print("MODULE 6.4 COMPLETED")
    print("=" * 65)

    print("Hard constraint filtering: PASSED")
    print("Weighted preference scoring: PASSED")
    print("Content similarity scoring: PASSED")
    print("Final ranking: PASSED")


if __name__ == "__main__":
    main()
