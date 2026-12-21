
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.6: RECOMMENDATION EVALUATION
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommendations.similarity_ranking import SimilarityRanker


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATALOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
    / "automobile_recommendation_catalog.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "recommendations"

CSV_OUTPUT = (
    REPORT_DIR / "module_6_6_graded_evaluation_results.csv"
)
JSON_OUTPUT = (
    REPORT_DIR / "module_6_6_graded_evaluation_summary.json"
)


class RecommendationEvaluator:

    RELEVANCE_THRESHOLD = 2

    def __init__(self, catalogue_path=CATALOG_PATH):

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        if not Path(catalogue_path).exists():
            raise FileNotFoundError(
                f"Recommendation catalogue not found: {catalogue_path}"
            )

        self.catalogue = pd.read_csv(
            catalogue_path
        ).reset_index(drop=True)

        self.total_catalogue_vehicles = len(self.catalogue)
        self.total_manufacturers = self.catalogue["make"].nunique()

        self.recommender = SimilarityRanker()

        # Build mapping from the exact catalogue used by SimilarityRanker.
        ranking_catalogue = (
            self.recommender.catalogue.reset_index(drop=True)
        )

        feature_matrix = self.recommender.recommender.feature_matrix

        if "vehicle_id" not in ranking_catalogue.columns:
            raise ValueError(
                "SimilarityRanker catalogue is missing vehicle_id."
            )

        if len(feature_matrix) != len(ranking_catalogue):
            raise ValueError(
                "Feature matrix and ranking catalogue have "
                "different row counts."
            )

        if ranking_catalogue["vehicle_id"].duplicated().any():
            raise ValueError(
                "Duplicate vehicle IDs found in ranking catalogue."
            )

        self.vehicle_id_to_index = {
            vehicle_id: index
            for index, vehicle_id in enumerate(
                ranking_catalogue["vehicle_id"]
            )
        }

        evaluator_ids = set(self.catalogue["vehicle_id"])
        ranker_ids = set(self.vehicle_id_to_index)

        if evaluator_ids != ranker_ids:
            raise ValueError(
                "Evaluator and ranking catalogues contain "
                "different vehicle IDs."
            )

        self.all_recommended_ids = set()

        print(
            "INFO: Recommendation evaluator initialized "
            f"with {self.total_catalogue_vehicles} vehicles."
        )

    @staticmethod
    def precision_at_k(recommended_ids, relevant_ids, k):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        top_k = recommended_ids[:k]

        if not top_k:
            return 0.0

        hits = sum(
            vehicle_id in relevant_ids
            for vehicle_id in top_k
        )

        return hits / len(top_k)

    @staticmethod
    def recall_at_k(recommended_ids, relevant_ids, k):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        if not relevant_ids:
            return 0.0

        top_k = recommended_ids[:k]

        hits = sum(
            vehicle_id in relevant_ids
            for vehicle_id in top_k
        )

        return hits / len(relevant_ids)

    @staticmethod
    def hit_rate_at_k(recommended_ids, relevant_ids, k):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        top_k = recommended_ids[:k]

        return float(
            any(
                vehicle_id in relevant_ids
                for vehicle_id in top_k
            )
        )

    @staticmethod
    def average_precision_at_k(recommended_ids, relevant_ids, k):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        if not relevant_ids:
            return 0.0

        top_k = recommended_ids[:k]

        hits = 0
        precision_sum = 0.0

        for position, vehicle_id in enumerate(top_k, start=1):

            if vehicle_id in relevant_ids:
                hits += 1
                precision_sum += hits / position

        denominator = min(len(relevant_ids), k)

        if denominator == 0:
            return 0.0

        return precision_sum / denominator

    @staticmethod
    def ndcg_at_k(recommended_ids, relevance_scores, k):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        top_k = recommended_ids[:k]

        if not top_k:
            return 0.0

        actual_gains = np.array(
            [
                relevance_scores.get(vehicle_id, 0)
                for vehicle_id in top_k
            ],
            dtype=float
        )

        discounts = np.log2(
            np.arange(2, len(actual_gains) + 2)
        )

        dcg = np.sum(
            (2 ** actual_gains - 1) / discounts
        )

        ideal_gains = sorted(
            relevance_scores.values(),
            reverse=True
        )[:k]

        if not ideal_gains:
            return 0.0

        ideal_discounts = np.log2(
            np.arange(2, len(ideal_gains) + 2)
        )

        idcg = np.sum(
            (2 ** np.array(ideal_gains) - 1)
            / ideal_discounts
        )

        if idcg == 0:
            return 0.0

        return float(dcg / idcg)

    @staticmethod
    def calculate_relevance(
        vehicle,
        hard_constraints,
        soft_preferences
    ):
        """
        Graded synthetic relevance.

        0 = No soft preferences matched or hard constraint failed
        1 = Less than 50% matched
        2 = At least 50% but less than 75% matched
        3 = At least 75% but less than 100% matched
        4 = All soft preferences matched
        """

        column_mapping = {
            "fuel_type": "fuel-type",
            "body_style": "body-style",
            "drive_wheels": "drive-wheels",
            "num_of_doors": "num-of-doors",
            "num_of_cylinders": "num-of-cylinders",
            "engine_size": "engine-size",
            "budget": "dataset_price",
            "average_mpg": "average_mpg",
            "horsepower": "horsepower",
        }

        def get_value(key):

            column = column_mapping.get(key, key)

            if column not in vehicle.index:
                return None

            return vehicle[column]

        # Validate hard constraints first.
        for preference, required_value in hard_constraints.items():

            if preference.endswith("_min"):

                base = preference[:-4]
                actual = get_value(base)

                if actual is None or pd.isna(actual):
                    return 0

                if actual < required_value:
                    return 0

            elif preference.endswith("_max"):

                base = preference[:-4]
                actual = get_value(base)

                if actual is None or pd.isna(actual):
                    return 0

                if actual > required_value:
                    return 0

            else:

                actual = get_value(preference)

                if actual is None or pd.isna(actual):
                    return 0

                if str(actual).strip().lower() != str(
                    required_value
                ).strip().lower():
                    return 0

        if not soft_preferences:
            return 0

        matched = 0

        for preference, desired_value in soft_preferences.items():

            if preference.endswith("_min"):

                base = preference[:-4]
                actual = get_value(base)

                if actual is not None and pd.notna(actual):
                    if actual >= desired_value:
                        matched += 1

            elif preference.endswith("_max"):

                base = preference[:-4]
                actual = get_value(base)

                if actual is not None and pd.notna(actual):
                    if actual <= desired_value:
                        matched += 1

            else:

                actual = get_value(preference)

                if actual is not None and pd.notna(actual):
                    if str(actual).strip().lower() == str(
                        desired_value
                    ).strip().lower():
                        matched += 1

        relevance_ratio = matched / len(soft_preferences)

        if matched == 0:
            return 0

        if relevance_ratio == 1:
            return 4

        if relevance_ratio >= 0.75:
            return 3

        if relevance_ratio >= 0.50:
            return 2

        return 1

    def generate_relevance_labels(
        self,
        hard_constraints,
        soft_preferences
    ):

        print("INFO: Generating graded synthetic relevance labels...")

        relevance = {}

        for _, vehicle in self.catalogue.iterrows():

            vehicle_id = vehicle["vehicle_id"]

            relevance[vehicle_id] = self.calculate_relevance(
                vehicle=vehicle,
                hard_constraints=hard_constraints,
                soft_preferences=soft_preferences
            )

        relevant_ids = {
            vehicle_id
            for vehicle_id, score in relevance.items()
            if score >= self.RELEVANCE_THRESHOLD
        }

        relevance_distribution = {
            score: sum(
                value == score
                for value in relevance.values()
            )
            for score in range(5)
        }

        print(
            "INFO: Vehicles meeting relevance threshold "
            f"({self.RELEVANCE_THRESHOLD}+): {len(relevant_ids)}"
        )

        print("INFO: Relevance distribution:")

        for score, count in relevance_distribution.items():
            print(f"  Score {score}: {count} vehicles")

        return relevance, relevant_ids

    def calculate_diversity(self, recommendations):
        """
        Calculate intra-list diversity using pairwise cosine distance.

        Vehicle IDs are mapped to their original feature-matrix
        positions to preserve correct catalogue alignment.
        """

        if recommendations is None or len(recommendations) < 2:
            return 0.0

        if "vehicle_id" not in recommendations.columns:
            raise ValueError(
                "Recommendations are missing vehicle_id."
            )

        feature_matrix = self.recommender.recommender.feature_matrix

        recommended_ids = recommendations[
            "vehicle_id"
        ].tolist()

        try:
            selected_indices = [
                self.vehicle_id_to_index[vehicle_id]
                for vehicle_id in recommended_ids
            ]

        except KeyError as error:
            raise ValueError(
                "Recommended vehicle ID not found in feature catalogue: "
                f"{error.args[0]}"
            ) from error

        vectors = feature_matrix[
            np.asarray(selected_indices, dtype=int)
        ]

        norms = np.linalg.norm(vectors, axis=1)

        similarities = []

        for i in range(len(vectors)):

            for j in range(i + 1, len(vectors)):

                denominator = norms[i] * norms[j]

                if denominator == 0:
                    similarity = 0.0

                else:
                    similarity = float(
                        np.dot(vectors[i], vectors[j])
                        / denominator
                    )

                    similarity = float(
                        np.clip(similarity, -1.0, 1.0)
                    )

                similarities.append(similarity)

        if not similarities:
            return 0.0

        diversity = 1.0 - float(np.mean(similarities))

        return float(
            np.clip(diversity, 0.0, 1.0)
        )

    def evaluate_profile(
        self,
        profile_name,
        hard_constraints,
        soft_preferences,
        k_values=(5, 10)
    ):

        if not k_values or any(k <= 0 for k in k_values):
            raise ValueError("All K values must be greater than zero.")

        print(f"\nINFO: Evaluating profile: {profile_name}")

        recommendations = self.recommender.rank_recommendations(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            top_n=max(k_values)
        )

        if recommendations is None or recommendations.empty:
            print("WARNING: No recommendations generated.")
            return []

        relevance, relevant_ids = self.generate_relevance_labels(
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences
        )

        recommended_ids = recommendations[
            "vehicle_id"
        ].tolist()

        self.all_recommended_ids.update(recommended_ids)

        results = []

        for k in k_values:

            precision = self.precision_at_k(
                recommended_ids,
                relevant_ids,
                k
            )

            recall = self.recall_at_k(
                recommended_ids,
                relevant_ids,
                k
            )

            hit_rate = self.hit_rate_at_k(
                recommended_ids,
                relevant_ids,
                k
            )

            average_precision = self.average_precision_at_k(
                recommended_ids,
                relevant_ids,
                k
            )

            ndcg = self.ndcg_at_k(
                recommended_ids,
                relevance,
                k
            )

            results.append({
                "profile": profile_name,
                "k": k,
                "precision_at_k": precision,
                "recall_at_k": recall,
                "hit_rate_at_k": hit_rate,
                "map_at_k": average_precision,
                "ndcg_at_k": ndcg,
                "relevance_source": "synthetic_proxy"
            })

        diversity = self.calculate_diversity(recommendations)

        manufacturer_count = recommendations["make"].nunique()
        recommended_count = len(recommendations)

        profile_catalogue_share = (
            recommended_count / self.total_catalogue_vehicles
        )

        profile_manufacturer_share = (
            manufacturer_count / self.total_manufacturers
            if self.total_manufacturers
            else 0.0
        )

        for result in results:

            result["intra_list_diversity"] = diversity

            result["unique_manufacturers"] = manufacturer_count

            result["profile_manufacturer_coverage"] = (
                profile_manufacturer_share
            )

            result["recommended_vehicle_count"] = recommended_count

            result["profile_catalogue_share"] = (
                profile_catalogue_share
            )

        return results

    def save_results(self, results):

        if not results:
            raise ValueError("No evaluation results to save.")

        results_df = pd.DataFrame(results)

        global_catalogue_coverage = (
            len(self.all_recommended_ids)
            / self.total_catalogue_vehicles
            if self.total_catalogue_vehicles
            else 0.0
        )

        recommended_rows = self.catalogue[
            self.catalogue["vehicle_id"].isin(
                self.all_recommended_ids
            )
        ]

        global_manufacturer_count = (
            recommended_rows["make"].nunique()
            if not recommended_rows.empty
            else 0
        )

        global_manufacturer_coverage = (
            global_manufacturer_count / self.total_manufacturers
            if self.total_manufacturers
            else 0.0
        )

        results_df.to_csv(
            CSV_OUTPUT,
            index=False
        )

        summary = {
            "evaluation_type": (
                "Offline evaluation using graded synthetic proxy "
                "relevance labels"
            ),

            "actual_user_feedback_available": False,

            "relevance_scale": {
                "0": "No soft preferences matched or hard constraint failed",
                "1": "Less than 50% of soft preferences matched",
                "2": "At least 50% but less than 75% matched",
                "3": "At least 75% but less than 100% matched",
                "4": "All soft preferences matched"
            },

            "relevance_threshold_for_binary_metrics": (
                self.RELEVANCE_THRESHOLD
            ),

            "catalogue_vehicle_count": self.total_catalogue_vehicles,

            "profiles_evaluated": int(
                results_df["profile"].nunique()
            ),

            "global_catalogue_coverage": global_catalogue_coverage,

            "unique_vehicles_recommended_across_profiles": len(
                self.all_recommended_ids
            ),

            "global_manufacturer_coverage": (
                global_manufacturer_coverage
            ),

            "unique_manufacturers_recommended_across_profiles": (
                global_manufacturer_count
            ),

            "metrics": results,

            "limitations": [
                "Relevance labels are synthetic, not real user judgments.",
                "Results depend on the selected preference profiles.",
                "Metrics do not establish real-world user satisfaction.",
                "Global catalogue coverage is based on unique vehicles "
                "recommended across evaluated profiles.",
                "Global manufacturer coverage is based on manufacturers "
                "represented in those recommendations."
            ]
        }

        with open(
            JSON_OUTPUT,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nCSV saved: {CSV_OUTPUT}")
        print(f"JSON saved: {JSON_OUTPUT}")

        print("\nGLOBAL COVERAGE ACROSS ALL PROFILES")

        print(
            "Unique recommended vehicles: "
            f"{len(self.all_recommended_ids)}"
        )

        print(
            "Global catalogue coverage: "
            f"{global_catalogue_coverage:.4f}"
        )

        print(
            "Unique recommended manufacturers: "
            f"{global_manufacturer_count}"
        )

        print(
            "Global manufacturer coverage: "
            f"{global_manufacturer_coverage:.4f}"
        )

        return results_df

    @staticmethod
    def display_results(results_df):

        print("\n" + "=" * 95)
        print("RECOMMENDATION EVALUATION RESULTS")
        print("=" * 95)

        display_columns = [
            "profile",
            "k",
            "precision_at_k",
            "recall_at_k",
            "hit_rate_at_k",
            "map_at_k",
            "ndcg_at_k",
            "intra_list_diversity"
        ]

        print(
            results_df[display_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}"
            )
        )

        print(
            "\nPER-PROFILE MANUFACTURER AND CATALOGUE SHARE"
        )

        coverage_columns = [
            "profile",
            "recommended_vehicle_count",
            "unique_manufacturers",
            "profile_manufacturer_coverage",
            "profile_catalogue_share"
        ]

        print(
            results_df[
                coverage_columns
            ].drop_duplicates(
                subset=["profile"]
            ).to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}"
            )
        )


def main():

    print("=" * 85)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.6: RECOMMENDATION EVALUATION")
    print("=" * 85)

    evaluator = RecommendationEvaluator()

    profiles = [
        {
            "name": "PROFILE_001",

            "hard_constraints": {
                "fuel_type": "gas",
                "budget_max": 20000
            },

            "soft_preferences": {
                "make": "toyota",
                "body_style": "sedan",
                "average_mpg_min": 25,
                "horsepower_min": 80
            }
        },

        {
            "name": "PROFILE_002",

            "hard_constraints": {
                "budget_max": 30000,
                "drive_wheels": "rwd"
            },

            "soft_preferences": {
                "make": "bmw",
                "horsepower_min": 100,
                "engine_size_min": 150
            }
        },

        {
            "name": "PROFILE_003",

            "hard_constraints": {
                "budget_max": 15000
            },

            "soft_preferences": {
                "fuel_type": "gas",
                "average_mpg_min": 30,
                "body_style": "hatchback"
            }
        }
    ]

    all_results = []

    for profile in profiles:

        profile_results = evaluator.evaluate_profile(
            profile_name=profile["name"],
            hard_constraints=profile["hard_constraints"],
            soft_preferences=profile["soft_preferences"],
            k_values=(5, 10)
        )

        all_results.extend(profile_results)

    if not all_results:
        raise ValueError(
            "Evaluation failed: no results generated."
        )

    results_df = evaluator.save_results(all_results)

    evaluator.display_results(results_df)

    print("\n" + "=" * 85)
    print("MODULE 6.6 GRADED EVALUATION COMPLETED")
    print("=" * 85)

    print("Precision@K: CALCULATED")
    print("Recall@K: CALCULATED")
    print("Hit Rate@K: CALCULATED")
    print("MAP@K: CALCULATED")
    print("NDCG@K: CALCULATED")
    print("Intra-list diversity: CALCULATED")
    print("Manufacturer coverage: CALCULATED")
    print("Catalogue coverage: CALCULATED")

    print(
        "\nNOTE: Metrics use graded synthetic proxy relevance labels, "
        "not actual user feedback."
    )


if __name__ == "__main__":
    main()
