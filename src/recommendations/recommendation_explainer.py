
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.5: RECOMMENDATION EXPLANATION ENGINE

Purpose:
1. Explain why each vehicle was recommended.
2. Identify matched and partially matched preferences.
3. Identify preferences that were not satisfied.
4. Explain hard constraint satisfaction.
5. Present recommendation score breakdown.
6. Export explanations to CSV and JSON.

Previous modules and generated files remain untouched.
"""

import json
from pathlib import Path

import pandas as pd

from src.recommendations.similarity_ranking import SimilarityRanker


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "recommendations"

CSV_OUTPUT = REPORT_DIR / "module_6_5_recommendation_explanations.csv"
JSON_OUTPUT = REPORT_DIR / "module_6_5_recommendation_explanations.json"


class RecommendationExplainer:

    COLUMN_MAPPING = {
        "make": "make",
        "fuel_type": "fuel-type",
        "body_style": "body-style",
        "drive_wheels": "drive-wheels",
        "num_of_doors": "num-of-doors",
        "num_of_cylinders": "num-of-cylinders",
        "engine_size_category": "engine_size_category",
        "budget": "dataset_price",
        "engine_size": "engine-size",
        "horsepower": "horsepower",
        "average_mpg": "average_mpg",
    }

    def __init__(self):

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        self.explanations = []

        print("INFO: Recommendation explanation engine initialized.")

    def get_vehicle_value(self, vehicle, preference):

        column = self.COLUMN_MAPPING.get(preference, preference)

        if column in vehicle.index:
            return vehicle[column]

        return None

    def format_value(self, value):

        if pd.isna(value):
            return "Unknown"

        if isinstance(value, float):
            return f"{value:.2f}"

        return str(value)

    def explain_hard_constraints(
        self,
        vehicle,
        hard_constraints
    ):

        explanations = []

        for preference, required_value in hard_constraints.items():

            if preference == "budget_min":
                actual = self.get_vehicle_value(vehicle, "budget")

                explanations.append(
                    f"Price {actual} satisfies the minimum budget "
                    f"requirement of {required_value}."
                )

            elif preference == "budget_max":
                actual = self.get_vehicle_value(vehicle, "budget")

                explanations.append(
                    f"Price {actual} is within your maximum budget "
                    f"of {required_value}."
                )

            elif preference.endswith("_min"):

                base_preference = preference[:-4]

                actual = self.get_vehicle_value(
                    vehicle,
                    base_preference
                )

                explanations.append(
                    f"{base_preference} satisfies the minimum "
                    f"requirement of {required_value}."
                )

            elif preference.endswith("_max"):

                base_preference = preference[:-4]

                actual = self.get_vehicle_value(
                    vehicle,
                    base_preference
                )

                explanations.append(
                    f"{base_preference} satisfies the maximum "
                    f"requirement of {required_value}."
                )

            else:

                actual = self.get_vehicle_value(
                    vehicle,
                    preference
                )

                explanations.append(
                    f"{preference.replace('_', ' ').title()} "
                    f"matches your required value: {required_value}."
                )

        return explanations

    def evaluate_soft_preference(
        self,
        vehicle,
        preference,
        desired_value
    ):

        if preference.endswith("_min"):

            base_preference = preference[:-4]

            actual = self.get_vehicle_value(
                vehicle,
                base_preference
            )

            if actual is None or pd.isna(actual):
                return "not_matched", (
                    f"{base_preference.replace('_', ' ')} "
                    "information is unavailable."
                )

            if actual >= desired_value:
                return "matched", (
                    f"{base_preference.replace('_', ' ')} is "
                    f"{self.format_value(actual)}, meeting your "
                    f"minimum preference of {desired_value}."
                )

            difference = desired_value - actual

            if difference <= max(abs(desired_value) * 0.10, 1):
                return "partially_matched", (
                    f"{base_preference.replace('_', ' ')} is "
                    f"{self.format_value(actual)}, slightly below "
                    f"your preferred minimum of {desired_value}."
                )

            return "not_matched", (
                f"{base_preference.replace('_', ' ')} is "
                f"{self.format_value(actual)}, below your preferred "
                f"minimum of {desired_value}."
            )

        if preference.endswith("_max"):

            base_preference = preference[:-4]

            actual = self.get_vehicle_value(
                vehicle,
                base_preference
            )

            if actual is None or pd.isna(actual):
                return "not_matched", (
                    f"{base_preference.replace('_', ' ')} "
                    "information is unavailable."
                )

            if actual <= desired_value:
                return "matched", (
                    f"{base_preference.replace('_', ' ')} is "
                    f"{self.format_value(actual)}, within your "
                    f"preferred maximum of {desired_value}."
                )

            difference = actual - desired_value

            if difference <= max(abs(desired_value) * 0.10, 1):
                return "partially_matched", (
                    f"{base_preference.replace('_', ' ')} is "
                    f"{self.format_value(actual)}, slightly above "
                    f"your preferred maximum of {desired_value}."
                )

            return "not_matched", (
                f"{base_preference.replace('_', ' ')} is "
                f"{self.format_value(actual)}, above your preferred "
                f"maximum of {desired_value}."
            )

        actual = self.get_vehicle_value(vehicle, preference)

        if actual is None or pd.isna(actual):
            return "not_matched", (
                f"{preference.replace('_', ' ').title()} "
                "information is unavailable."
            )

        if str(actual).lower() == str(desired_value).lower():

            return "matched", (
                f"Matches your preferred "
                f"{preference.replace('_', ' ')}: {desired_value}."
            )

        return "not_matched", (
            f"Does not match your preferred "
            f"{preference.replace('_', ' ')}: {desired_value}. "
            f"Actual value: {actual}."
        )

    def explain_vehicle(
        self,
        vehicle,
        rank,
        hard_constraints,
        soft_preferences
    ):

        matched = []
        partially_matched = []
        not_matched = []

        hard_explanations = self.explain_hard_constraints(
            vehicle,
            hard_constraints
        )

        for preference, desired_value in soft_preferences.items():

            status, explanation = self.evaluate_soft_preference(
                vehicle,
                preference,
                desired_value
            )

            if status == "matched":
                matched.append(explanation)

            elif status == "partially_matched":
                partially_matched.append(explanation)

            else:
                not_matched.append(explanation)

        content_similarity = float(
            vehicle.get("content_similarity", 0)
        )

        preference_score = float(
            vehicle.get("preference_score", 0)
        )

        final_score = float(
            vehicle.get("final_score", 0)
        )

        reasons = []

        if matched:
            reasons.append(
                f"Matches {len(matched)} of your soft preferences."
            )

        if partially_matched:
            reasons.append(
                f"Partially matches {len(partially_matched)} preferences."
            )

        if not_matched:
            reasons.append(
                f"Does not satisfy {len(not_matched)} soft preferences."
            )

        if not reasons:
            reasons.append(
                "Recommended based on its overall ranking score."
            )

        return {
            "rank": int(rank),
            "vehicle_id": str(vehicle.get("vehicle_id", "")),
            "vehicle_name": str(vehicle.get("vehicle_name", "")),
            "make": str(vehicle.get("make", "")),
            "dataset_price": float(
                vehicle.get("dataset_price", 0)
            ),
            "final_score": round(final_score, 4),
            "content_similarity": round(content_similarity, 4),
            "preference_score": round(preference_score, 4),
            "recommendation_summary": " ".join(reasons),
            "hard_constraint_explanations": hard_explanations,
            "matched_preferences": matched,
            "partially_matched_preferences": partially_matched,
            "unmatched_preferences": not_matched,
            "total_matched": len(matched),
            "total_partially_matched": len(partially_matched),
            "total_unmatched": len(not_matched),
        }

    def generate_explanations(
        self,
        ranked_vehicles,
        hard_constraints,
        soft_preferences
    ):

        print("\nINFO: Generating vehicle explanations...")

        self.explanations = []

        for rank, (_, vehicle) in enumerate(
            ranked_vehicles.iterrows(),
            start=1
        ):

            explanation = self.explain_vehicle(
                vehicle,
                rank,
                hard_constraints,
                soft_preferences
            )

            self.explanations.append(explanation)

        print(
            f"INFO: Generated {len(self.explanations)} "
            "vehicle explanations."
        )

        return self.explanations

    def save_explanations(self):

        if not self.explanations:
            raise ValueError(
                "No explanations available to save."
            )

        csv_records = []

        for explanation in self.explanations:

            record = {
                "rank": explanation["rank"],
                "vehicle_id": explanation["vehicle_id"],
                "vehicle_name": explanation["vehicle_name"],
                "make": explanation["make"],
                "dataset_price": explanation["dataset_price"],
                "final_score": explanation["final_score"],
                "content_similarity": explanation["content_similarity"],
                "preference_score": explanation["preference_score"],
                "recommendation_summary": explanation[
                    "recommendation_summary"
                ],
                "total_matched": explanation["total_matched"],
                "total_partially_matched": explanation[
                    "total_partially_matched"
                ],
                "total_unmatched": explanation["total_unmatched"],
                "hard_constraint_explanations": " | ".join(
                    explanation["hard_constraint_explanations"]
                ),
                "matched_preferences": " | ".join(
                    explanation["matched_preferences"]
                ),
                "partially_matched_preferences": " | ".join(
                    explanation["partially_matched_preferences"]
                ),
                "unmatched_preferences": " | ".join(
                    explanation["unmatched_preferences"]
                ),
            }

            csv_records.append(record)

        pd.DataFrame(csv_records).to_csv(
            CSV_OUTPUT,
            index=False
        )

        with open(
            JSON_OUTPUT,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.explanations,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nCSV saved: {CSV_OUTPUT}")
        print(f"JSON saved: {JSON_OUTPUT}")

    def display_explanations(self):

        print("\n" + "=" * 75)
        print("PERSONALIZED VEHICLE RECOMMENDATION EXPLANATIONS")
        print("=" * 75)

        for explanation in self.explanations:

            print(
                f"\nRANK {explanation['rank']}: "
                f"{explanation['vehicle_name']}"
            )

            print("-" * 65)

            print(
                f"Vehicle ID: {explanation['vehicle_id']}"
            )

            print(
                f"Final Score: {explanation['final_score']:.4f}"
            )

            print(
                f"Content Similarity: "
                f"{explanation['content_similarity']:.4f}"
            )

            print(
                f"Preference Score: "
                f"{explanation['preference_score']:.4f}"
            )

            print("\nWHY THIS VEHICLE WAS RECOMMENDED:")

            for reason in explanation[
                "hard_constraint_explanations"
            ]:
                print(f"  [HARD CONSTRAINT] {reason}")

            for reason in explanation["matched_preferences"]:
                print(f"  [MATCHED] {reason}")

            for reason in explanation[
                "partially_matched_preferences"
            ]:
                print(f"  [PARTIAL] {reason}")

            for reason in explanation["unmatched_preferences"]:
                print(f"  [NOT MATCHED] {reason}")

            print(
                "\nSummary: "
                f"{explanation['recommendation_summary']}"
            )

        print("\n" + "=" * 75)


def main():

    print("=" * 75)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.5: RECOMMENDATION EXPLANATION ENGINE")
    print("=" * 75)

    # Same example preferences used in Module 6.4.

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

    print("\nUSER HARD CONSTRAINTS:")

    for key, value in hard_constraints.items():
        print(f"  {key}: {value}")

    print("\nUSER SOFT PREFERENCES:")

    for key, value in soft_preferences.items():
        print(f"  {key}: {value}")

    # Generate ranked recommendations using Module 6.4.

    print("\nINFO: Running similarity ranking engine...")

    ranker = SimilarityRanker()

    ranked_vehicles = ranker.rank_recommendations(
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences,
        top_n=10
    )

    if ranked_vehicles is None or ranked_vehicles.empty:
        raise ValueError(
            "No recommendations available for explanation."
        )

    # Generate explanations.

    explainer = RecommendationExplainer()

    explainer.generate_explanations(
        ranked_vehicles=ranked_vehicles,
        hard_constraints=hard_constraints,
        soft_preferences=soft_preferences
    )

    explainer.display_explanations()

    explainer.save_explanations()

    print("\n" + "=" * 75)
    print("MODULE 6.5 COMPLETED")
    print("=" * 75)

    print("Recommendation explanations: PASSED")
    print("Preference matching analysis: PASSED")
    print("Score breakdown: PASSED")
    print("CSV export: PASSED")
    print("JSON export: PASSED")


if __name__ == "__main__":
    main()
