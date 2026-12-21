
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.9: RECOMMENDATION SYSTEM TESTING

Tests:
1. Valid preference combinations.
2. Invalid user inputs.
3. No matching vehicles.
4. Missing optional preferences.
5. Ranking consistency.
6. Recommendation output integrity.
7. Hard constraint satisfaction.
8. Duplicate recommendation prevention.
9. Rank order validation.
10. Invalid custom weight validation.

Uses Python's built-in unittest framework.

Existing datasets, models and reports are not modified.
"""

import unittest
import contextlib
import io

import numpy as np
import pandas as pd

from src.recommendations.recommendation_engine import (
    VehicleRecommendationEngine
)


class TestVehicleRecommendationEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        print("\n" + "=" * 80)
        print("MODULE 6.9: RECOMMENDATION SYSTEM TESTING")
        print("=" * 80)

        with contextlib.redirect_stdout(io.StringIO()):
            cls.engine = VehicleRecommendationEngine()

        print("\nRecommendation engine initialized for testing.")

    # --------------------------------------------------------
    # HELPER FUNCTION
    # --------------------------------------------------------

    def generate_test_recommendations(
        self,
        hard_constraints=None,
        soft_preferences=None,
        top_n=10
    ):

        with contextlib.redirect_stdout(io.StringIO()):

            result = self.engine.generate_recommendations(
                hard_constraints=hard_constraints or {},
                soft_preferences=soft_preferences or {},
                user_id="TEST_USER",
                top_n=top_n,
                content_weight=0.5,
                preference_weight=0.5,
                save_results=False,
                show_explanations=False
            )

        return result

    # --------------------------------------------------------
    # TEST 1: VALID PREFERENCE COMBINATION
    # --------------------------------------------------------

    def test_valid_preference_combination(self):

        print("\nTEST 1: Valid preference combination")

        result = self.generate_test_recommendations(
            hard_constraints={
                "fuel_type": "gas",
                "budget_max": 20000
            },
            soft_preferences={
                "make": "toyota",
                "body_style": "sedan",
                "average_mpg_min": 25,
                "horsepower_min": 80
            },
            top_n=10
        )

        recommendations = result["recommendations"]

        self.assertIsInstance(recommendations, pd.DataFrame)
        self.assertGreater(len(recommendations), 0)
        self.assertLessEqual(len(recommendations), 10)

        self.assertEqual(
            result["profile"]["user_id"],
            "TEST_USER"
        )

        print("PASSED: Valid preferences generated recommendations.")

    # --------------------------------------------------------
    # TEST 2: INVALID USER INPUT
    # --------------------------------------------------------

    def test_invalid_top_n(self):

        print("\nTEST 2: Invalid user input")

        with self.assertRaises(ValueError):

            self.generate_test_recommendations(
                hard_constraints={"fuel_type": "gas"},
                soft_preferences={},
                top_n=0
            )

        print("PASSED: Invalid top_n correctly rejected.")

    # --------------------------------------------------------
    # TEST 3: NO MATCHING VEHICLES
    # --------------------------------------------------------

    def test_no_matching_vehicles(self):

        print("\nTEST 3: No matching vehicles")

        result = self.generate_test_recommendations(
            hard_constraints={
                "budget_min": 1000000
            },
            soft_preferences={},
            top_n=10
        )

        recommendations = result["recommendations"]

        self.assertIsInstance(recommendations, pd.DataFrame)
        self.assertTrue(recommendations.empty)
        self.assertEqual(result["explanations"], [])

        print("PASSED: Empty recommendation result handled correctly.")

    # --------------------------------------------------------
    # TEST 4: MISSING OPTIONAL PREFERENCES
    # --------------------------------------------------------

    def test_missing_optional_preferences(self):

        print("\nTEST 4: Missing optional preferences")

        result = self.generate_test_recommendations(
            hard_constraints={"fuel_type": "gas"},
            soft_preferences={},
            top_n=5
        )

        recommendations = result["recommendations"]

        self.assertIsInstance(recommendations, pd.DataFrame)
        self.assertGreater(len(recommendations), 0)
        self.assertLessEqual(len(recommendations), 5)

        self.assertEqual(
            result["profile"]["soft_preferences"],
            {}
        )

        print("PASSED: Recommendations generated without optional preferences.")

    # --------------------------------------------------------
    # TEST 5: RANKING CONSISTENCY
    # --------------------------------------------------------

    def test_ranking_consistency(self):

        print("\nTEST 5: Ranking consistency")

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

        result_1 = self.generate_test_recommendations(
            hard_constraints,
            soft_preferences,
            top_n=10
        )

        result_2 = self.generate_test_recommendations(
            hard_constraints,
            soft_preferences,
            top_n=10
        )

        recommendations_1 = result_1["recommendations"]
        recommendations_2 = result_2["recommendations"]

        self.assertListEqual(
            recommendations_1["vehicle_id"].tolist(),
            recommendations_2["vehicle_id"].tolist()
        )

        np.testing.assert_allclose(
            recommendations_1["final_score"].to_numpy(),
            recommendations_2["final_score"].to_numpy(),
            rtol=1e-9,
            atol=1e-9
        )

        print("PASSED: Identical inputs produced identical rankings.")

    # --------------------------------------------------------
    # TEST 6: RECOMMENDATION OUTPUT INTEGRITY
    # --------------------------------------------------------

    def test_recommendation_output_integrity(self):

        print("\nTEST 6: Recommendation output integrity")

        result = self.generate_test_recommendations(
            hard_constraints={"fuel_type": "gas"},
            soft_preferences={"make": "toyota"},
            top_n=10
        )

        recommendations = result["recommendations"]

        required_columns = [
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
            "content_similarity",
            "preference_score",
            "final_score"
        ]

        for column in required_columns:
            self.assertIn(
                column,
                recommendations.columns,
                msg=f"Missing required column: {column}"
            )

        self.assertFalse(
            recommendations["vehicle_id"].isna().any()
        )

        self.assertFalse(
            recommendations["final_score"].isna().any()
        )

        self.assertTrue(
            np.isfinite(
                recommendations["final_score"].to_numpy()
            ).all()
        )

        self.assertTrue(
            recommendations["dataset_price"].gt(0).all()
        )

        print("PASSED: Recommendation output structure is valid.")

    # --------------------------------------------------------
    # TEST 7: HARD CONSTRAINT SATISFACTION
    # --------------------------------------------------------

    def test_hard_constraint_satisfaction(self):

        print("\nTEST 7: Hard constraint satisfaction")

        budget_limit = 20000

        result = self.generate_test_recommendations(
            hard_constraints={
                "fuel_type": "gas",
                "budget_max": budget_limit
            },
            soft_preferences={},
            top_n=10
        )

        recommendations = result["recommendations"]

        self.assertGreater(len(recommendations), 0)

        self.assertTrue(
            recommendations["fuel-type"]
            .astype(str)
            .str.lower()
            .eq("gas")
            .all()
        )

        self.assertTrue(
            recommendations["dataset_price"]
            .le(budget_limit)
            .all()
        )

        print("PASSED: All recommendations satisfy hard constraints.")

    # --------------------------------------------------------
    # TEST 8: DUPLICATE RECOMMENDATION PREVENTION
    # --------------------------------------------------------

    def test_duplicate_recommendation_prevention(self):

        print("\nTEST 8: Duplicate recommendation prevention")

        result = self.generate_test_recommendations(
            hard_constraints={"fuel_type": "gas"},
            soft_preferences={"make": "toyota"},
            top_n=10
        )

        recommendations = result["recommendations"]

        self.assertEqual(
            recommendations["vehicle_id"].nunique(),
            len(recommendations)
        )

        print("PASSED: No duplicate vehicle recommendations.")

    # --------------------------------------------------------
    # TEST 9: RANK ORDER VALIDATION
    # --------------------------------------------------------

    def test_rank_order_validation(self):

        print("\nTEST 9: Rank order validation")

        result = self.generate_test_recommendations(
            hard_constraints={"fuel_type": "gas"},
            soft_preferences={"body_style": "sedan"},
            top_n=10
        )

        recommendations = result["recommendations"]

        expected_ranks = list(
            range(1, len(recommendations) + 1)
        )

        self.assertEqual(
            recommendations["rank"].tolist(),
            expected_ranks
        )

        scores = recommendations["final_score"].to_numpy()

        self.assertTrue(
            np.all(scores[:-1] >= scores[1:])
        )

        print("PASSED: Recommendations are correctly ranked.")

    # --------------------------------------------------------
    # TEST 10: INVALID CUSTOM WEIGHTS
    # --------------------------------------------------------

    def test_invalid_custom_weights(self):

        print("\nTEST 10: Invalid custom weights")

        with self.assertRaises(ValueError):

            self.engine.ranking_engine.rank_recommendations(
                hard_constraints={"fuel_type": "gas"},
                soft_preferences={"make": "toyota"},
                top_n=5,
                custom_weights={"make": -1}
            )

        print("PASSED: Invalid custom weights correctly rejected.")

    # --------------------------------------------------------
    # TEST 11: UNSUPPORTED CUSTOM WEIGHT FIELD
    # --------------------------------------------------------

    def test_unsupported_custom_weight_field(self):

        print("\nTEST 11: Unsupported custom weight field")

        with self.assertRaises(ValueError):

            self.engine.ranking_engine.rank_recommendations(
                hard_constraints={"fuel_type": "gas"},
                soft_preferences={"make": "toyota"},
                top_n=5,
                custom_weights={"invalid_field": 2}
            )

        print("PASSED: Unsupported custom weight correctly rejected.")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\nStarting Module 6.9 test suite...\n")

    unittest.main(verbosity=2)
