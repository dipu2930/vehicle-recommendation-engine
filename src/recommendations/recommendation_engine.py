
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.7: RECOMMENDATION ENGINE INTEGRATION

Integrates:
1. PreferenceEngine              - Module 6.2
2. SimilarityRanker              - Module 6.4
3. RecommendationExplainer       - Module 6.5

Outputs:
- module_6_7_recommendations.csv
- module_6_7_recommendations.json
"""

import json
from pathlib import Path

import pandas as pd

from src.recommendations.preference_engineering import PreferenceEngine
from src.recommendations.similarity_ranking import SimilarityRanker
from src.recommendations.recommendation_explainer import (
    RecommendationExplainer
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "recommendations"

CSV_OUTPUT = REPORT_DIR / "module_6_7_recommendations.csv"
JSON_OUTPUT = REPORT_DIR / "module_6_7_recommendations.json"


# ============================================================
# RECOMMENDATION ENGINE
# ============================================================

class VehicleRecommendationEngine:
    """
    Main integration class for the vehicle recommendation system.
    """

    def __init__(self):

        print("=" * 85)
        print("VEHICLE RECOMMENDATION ENGINE")
        print("MODULE 6.7: RECOMMENDATION ENGINE INTEGRATION")
        print("=" * 85)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        print("\nINFO: Initializing preference engine...")
        self.preference_engine = PreferenceEngine()

        print("\nINFO: Initializing similarity ranking engine...")
        self.ranking_engine = SimilarityRanker()

        print("\nINFO: Initializing recommendation explanation engine...")
        self.explainer = RecommendationExplainer()

        self.last_profile = None
        self.last_recommendations = None
        self.last_explanations = None

        print("\nINFO: Recommendation engine initialized successfully.")

    # --------------------------------------------------------
    # 1. CREATE USER PREFERENCE PROFILE
    # --------------------------------------------------------

    def create_user_profile(
        self,
        hard_constraints=None,
        soft_preferences=None,
        user_id="USER_001"
    ):
        """
        Create and validate a user preference profile.
        """

        hard_constraints = hard_constraints or {}
        soft_preferences = soft_preferences or {}

        print("\n" + "=" * 70)
        print("STEP 1: USER PREFERENCE PROFILE")
        print("=" * 70)

        profile = self.preference_engine.create_preference_profile(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            user_id=user_id
        )

        self.last_profile = profile

        print(f"\nUser ID: {profile['user_id']}")
        print(f"Hard constraints: {profile['hard_constraints']}")
        print(f"Soft preferences: {profile['soft_preferences']}")
        print(f"Total preferences: {profile['preference_count']}")

        return profile

    # --------------------------------------------------------
    # 2. GENERATE RANKED RECOMMENDATIONS
    # --------------------------------------------------------

    def rank_vehicles(
        self,
        profile,
        top_n=10,
        content_weight=0.5,
        preference_weight=0.5,
        custom_weights=None
    ):
        """
        Generate ranked vehicle recommendations using Module 6.4.
        """

        print("\n" + "=" * 70)
        print("STEP 2: VEHICLE RANKING")
        print("=" * 70)

        hard_constraints = profile["hard_constraints"]
        soft_preferences = profile["soft_preferences"]

        recommendations = self.ranking_engine.rank_recommendations(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            top_n=top_n,
            content_weight=content_weight,
            preference_weight=preference_weight,
            custom_weights=custom_weights
        )

        if recommendations is None or recommendations.empty:
            print("\nWARNING: No vehicles satisfy the supplied hard constraints.")
            self.last_recommendations = pd.DataFrame()
            return self.last_recommendations

        recommendations = recommendations.reset_index(drop=True)

        self.last_recommendations = recommendations

        print(f"\nINFO: Generated {len(recommendations)} recommendations.")

        return recommendations

    # --------------------------------------------------------
    # 3. GENERATE EXPLANATIONS
    # --------------------------------------------------------

    def explain_recommendations(self, profile, recommendations):
        """
        Generate explanations using Module 6.5.
        """

        print("\n" + "=" * 70)
        print("STEP 3: RECOMMENDATION EXPLANATIONS")
        print("=" * 70)

        if recommendations is None or recommendations.empty:
            print("INFO: No recommendations available for explanation.")
            self.last_explanations = []
            return []

        explanations = self.explainer.generate_explanations(
            ranked_vehicles=recommendations,
            hard_constraints=profile["hard_constraints"],
            soft_preferences=profile["soft_preferences"]
        )

        self.last_explanations = explanations

        print(f"\nINFO: Generated {len(explanations)} explanations.")

        return explanations

    # --------------------------------------------------------
    # 4. DISPLAY RECOMMENDATIONS
    # --------------------------------------------------------

    @staticmethod
    def display_recommendations(recommendations):
        """
        Display the ranked recommendations.
        """

        print("\n" + "=" * 85)
        print("TOP VEHICLE RECOMMENDATIONS")
        print("=" * 85)

        if recommendations is None or recommendations.empty:
            print("No matching vehicles found.")
            return

        display_columns = [
            "rank",
            "vehicle_id",
            "vehicle_name",
            "make",
            "body-style",
            "fuel-type",
            "engine-size",
            "horsepower",
            "average_mpg",
            "dataset_price",
            "final_score"
        ]

        available_columns = [
            column
            for column in display_columns
            if column in recommendations.columns
        ]

        print(
            recommendations[available_columns].to_string(
                index=False
            )
        )

        print("\nNOTE: dataset_price is the original dataset price.")
        print("Its currency has not been verified.")

    # --------------------------------------------------------
    # 5. DISPLAY EXPLANATIONS
    # --------------------------------------------------------

    def display_explanations(self):
        """
        Display explanations generated by Module 6.5.
        """

        print("\n" + "=" * 85)
        print("RECOMMENDATION EXPLANATIONS")
        print("=" * 85)

        if not self.last_explanations:
            print("No explanations available.")
            return

        self.explainer.display_explanations()

    # --------------------------------------------------------
    # 6. SAVE INTEGRATED RESULTS
    # --------------------------------------------------------

    def save_results(self, profile, recommendations, explanations):
        """
        Save Module 6.7 outputs separately.

        Existing Module 6.5 reports are not overwritten.
        """

        print("\n" + "=" * 70)
        print("STEP 4: SAVING INTEGRATED RESULTS")
        print("=" * 70)

        if recommendations is None or recommendations.empty:
            print("INFO: No recommendations to save.")
            return

        # Save ranked recommendation data.
        recommendations.to_csv(
            CSV_OUTPUT,
            index=False
        )

        # Build integrated JSON output.
        result = {
            "module": "6.7",
            "module_name": "Recommendation Engine Integration",
            "user_profile": profile,
            "recommendation_count": len(recommendations),
            "recommendations": recommendations.to_dict(
                orient="records"
            ),
            "explanations": explanations
        }

        with open(
            JSON_OUTPUT,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        print(f"\nCSV saved: {CSV_OUTPUT}")
        print(f"JSON saved: {JSON_OUTPUT}")

    # --------------------------------------------------------
    # 7. COMPLETE RECOMMENDATION WORKFLOW
    # --------------------------------------------------------

    def generate_recommendations(
        self,
        hard_constraints=None,
        soft_preferences=None,
        user_id="USER_001",
        top_n=10,
        content_weight=0.5,
        preference_weight=0.5,
        custom_weights=None,
        save_results=True,
        show_explanations=True
    ):
        """
        Execute the complete recommendation workflow.

        Returns:
            Dictionary containing:
            - profile
            - recommendations
            - explanations
        """

        print("\n" + "=" * 85)
        print("STARTING COMPLETE RECOMMENDATION WORKFLOW")
        print("=" * 85)

        # Step 1: Profile creation.
        profile = self.create_user_profile(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            user_id=user_id
        )

        # Step 2: Ranking.
        recommendations = self.rank_vehicles(
            profile=profile,
            top_n=top_n,
            content_weight=content_weight,
            preference_weight=preference_weight,
            custom_weights=custom_weights
        )

        if recommendations.empty:

            print("\n" + "=" * 85)
            print("RECOMMENDATION WORKFLOW COMPLETED")
            print("No vehicles matched the supplied hard constraints.")
            print("=" * 85)

            return {
                "profile": profile,
                "recommendations": recommendations,
                "explanations": []
            }

        # Step 3: Explanation generation.
        explanations = self.explain_recommendations(
            profile=profile,
            recommendations=recommendations
        )

        # Step 4: Display results.
        self.display_recommendations(recommendations)

        if show_explanations:
            self.display_explanations()

        # Step 5: Save results.
        if save_results:
            self.save_results(
                profile=profile,
                recommendations=recommendations,
                explanations=explanations
            )

        print("\n" + "=" * 85)
        print("MODULE 6.7 RECOMMENDATION WORKFLOW COMPLETED")
        print("=" * 85)

        return {
            "profile": profile,
            "recommendations": recommendations,
            "explanations": explanations
        }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    engine = VehicleRecommendationEngine()

    # --------------------------------------------------------
    # SAMPLE USER PREFERENCES
    # --------------------------------------------------------

    hard_constraints = {
        "fuel_type": "gas",
        "budget_max": 20000
    }

    soft_preferences = {
        "make": "toyota",
        "body_style": "sedan",
        "average_mpg_min": 25,
        "horsepower_min": 80
    }

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    result = engine.generate_recommendations(
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        user_id="USER_001",
        top_n=10,
        content_weight=0.5,
        preference_weight=0.5,
        save_results=True,
        show_explanations=True
    )

    print("\nFINAL SUMMARY")
    print("-" * 50)

    print(f"User ID: {result['profile']['user_id']}")
    print(
        f"Recommendations generated: "
        f"{len(result['recommendations'])}"
    )
    print(
        f"Explanations generated: "
        f"{len(result['explanations'])}"
    )


if __name__ == "__main__":
    main()
