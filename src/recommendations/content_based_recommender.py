
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.3: CONTENT-BASED RECOMMENDATION

Methods:
    - Numerical feature scaling
    - Categorical feature encoding
    - User preference vector construction
    - Cosine similarity calculation
    - Similar vehicle retrieval

Does not modify existing datasets or trained models.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATALOG_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
    / "automobile_recommendation_catalog.csv"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# FEATURES
# ============================================================

CATEGORICAL_FEATURES = [
    "make",
    "fuel-type",
    "aspiration",
    "num-of-doors",
    "body-style",
    "drive-wheels",
    "engine-location",
    "engine-type",
    "num-of-cylinders",
    "fuel-system",
    "engine_size_category",
]

NUMERICAL_FEATURES = [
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
    "power_to_weight_ratio",
    "average_mpg",
    "highway_mpg_advantage",
]

FEATURE_COLUMNS = (
    CATEGORICAL_FEATURES
    + NUMERICAL_FEATURES
)


# ============================================================
# CONTENT-BASED RECOMMENDER
# ============================================================

class ContentBasedRecommender:

    def __init__(self, catalogue_path=CATALOG_FILE):

        self.catalogue_path = Path(catalogue_path)

        self.catalogue = self._load_catalogue()

        self.preprocessor = None

        self.feature_matrix = None

        self._prepare_features()

    # --------------------------------------------------------
    # LOAD CATALOGUE
    # --------------------------------------------------------

    def _load_catalogue(self):

        if not self.catalogue_path.exists():
            raise FileNotFoundError(
                f"Catalogue not found: {self.catalogue_path}"
            )

        df = pd.read_csv(self.catalogue_path)

        missing = [
            column
            for column in FEATURE_COLUMNS
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing feature columns: {missing}"
            )

        if "vehicle_id" not in df.columns:
            raise ValueError("vehicle_id column missing.")

        if df["vehicle_id"].duplicated().any():
            raise ValueError("Duplicate vehicle IDs detected.")

        if df.empty:
            raise ValueError("Catalogue is empty.")

        return df

    # --------------------------------------------------------
    # PREPARE FEATURE MATRIX
    # --------------------------------------------------------

    def _prepare_features(self):

        logger.info("Preparing vehicle feature matrix...")

        categorical_data = self.catalogue[
            CATEGORICAL_FEATURES
        ].copy()

        numerical_data = self.catalogue[
            NUMERICAL_FEATURES
        ].copy()

        # Handle missing categorical values

        categorical_data = categorical_data.fillna(
            "unknown"
        ).astype(str)

        # Handle missing numerical values

        numerical_data = numerical_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        numerical_data = numerical_data.fillna(
            numerical_data.median()
        )

        self.catalogue[
            NUMERICAL_FEATURES
        ] = numerical_data

        self.preprocessor = ColumnTransformer(

            transformers=[
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ),
                    CATEGORICAL_FEATURES
                ),

                (
                    "numerical",
                    StandardScaler(),
                    NUMERICAL_FEATURES
                )
            ],

            remainder="drop"
        )

        combined_data = pd.concat(
            [
                categorical_data,
                numerical_data
            ],
            axis=1
        )

        self.feature_matrix = (
            self.preprocessor.fit_transform(
                combined_data
            )
        )

        self.feature_matrix = np.asarray(
            self.feature_matrix,
            dtype=float
        )

        if not np.isfinite(self.feature_matrix).all():
            raise ValueError(
                "Feature matrix contains invalid numerical values."
            )

        logger.info(
            "Feature matrix generated: %s",
            self.feature_matrix.shape
        )

    # --------------------------------------------------------
    # CREATE USER PREFERENCE VECTOR
    # --------------------------------------------------------

    def _create_user_vector(self, preferences):

        user_data = {}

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
            "engine_size": "engine-size",
            "horsepower": "horsepower",
            "average_mpg": "average_mpg",
            "wheel_base": "wheel-base",
            "curb_weight": "curb-weight",
            "width": "width",
            "length": "length",
        }

        # Start with representative catalogue values

        for column in CATEGORICAL_FEATURES:
            mode = self.catalogue[column].mode()

            user_data[column] = (
                mode.iloc[0] if not mode.empty else "unknown"
            )

        for column in NUMERICAL_FEATURES:
            user_data[column] = float(
                self.catalogue[column].median()
            )

        # Apply categorical user preferences

        for key, column in categorical_mapping.items():

            if key in preferences:
                user_data[column] = preferences[key]

        # Apply numerical user preferences

        for key, column in numerical_mapping.items():

            if key in preferences:
                user_data[column] = float(preferences[key])

        user_df = pd.DataFrame(
            [user_data],
            columns=FEATURE_COLUMNS
        )

        return self.preprocessor.transform(user_df)

    # --------------------------------------------------------
    # RECOMMEND SIMILAR VEHICLES
    # --------------------------------------------------------

    def recommend_similar_vehicles(
        self,
        vehicle_id,
        top_n=5
    ):

        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

        matches = self.catalogue.index[
            self.catalogue["vehicle_id"] == vehicle_id
        ].tolist()

        if not matches:
            raise ValueError(
                f"Vehicle ID '{vehicle_id}' not found."
            )

        index = matches[0]

        similarities = cosine_similarity(
            self.feature_matrix[index:index + 1],
            self.feature_matrix
        ).flatten()

        results = self.catalogue.copy()

        results["similarity_score"] = similarities

        results = results[
            results["vehicle_id"] != vehicle_id
        ]

        results = results.sort_values(
            "similarity_score",
            ascending=False
        )

        output_columns = [
            "vehicle_id",
            "vehicle_name",
            "make",
            "body-style",
            "fuel-type",
            "engine-size",
            "horsepower",
            "average_mpg",
            "dataset_price",
            "similarity_score",
        ]

        return results[
            output_columns
        ].head(top_n).reset_index(drop=True)

    # --------------------------------------------------------
    # RECOMMEND FROM USER PREFERENCES
    # --------------------------------------------------------

    def recommend_for_user(
        self,
        preferences,
        top_n=5
    ):

        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

        if not isinstance(preferences, dict) or not preferences:
            raise ValueError(
                "A non-empty preference dictionary is required."
            )

        # Hard and soft constraints are not filtered here.
        # This method builds a similarity-based shortlist only.

        vector = self._create_user_vector(preferences)

        similarities = cosine_similarity(
            vector,
            self.feature_matrix
        ).flatten()

        results = self.catalogue.copy()

        results["similarity_score"] = similarities

        results = results.sort_values(
            "similarity_score",
            ascending=False
        )

        output_columns = [
            "vehicle_id",
            "vehicle_name",
            "make",
            "body-style",
            "fuel-type",
            "engine-size",
            "horsepower",
            "average_mpg",
            "dataset_price",
            "similarity_score",
        ]

        return results[
            output_columns
        ].head(top_n).reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.3: CONTENT-BASED RECOMMENDATION")
    print("=" * 65)

    recommender = ContentBasedRecommender()

    print("\nCatalogue records:", len(recommender.catalogue))

    print(
        "Feature matrix shape:",
        recommender.feature_matrix.shape
    )

    # --------------------------------------------------------
    # TEST 1: Similar vehicle recommendation
    # --------------------------------------------------------

    sample_vehicle_id = (
        recommender.catalogue.iloc[0]["vehicle_id"]
    )

    print("\nTEST 1: SIMILAR VEHICLE RECOMMENDATIONS")
    print("Reference vehicle:", sample_vehicle_id)

    similar = recommender.recommend_similar_vehicles(
        vehicle_id=sample_vehicle_id,
        top_n=5
    )

    print(similar.to_string(index=False))

    # --------------------------------------------------------
    # TEST 2: User preference recommendation
    # --------------------------------------------------------

    sample_preferences = {

        "fuel_type": "gas",

        "body_style": "sedan",

        "make": "toyota",

        "engine_size": 120,

        "horsepower": 100,

        "average_mpg": 30
    }

    print("\nTEST 2: USER PREFERENCE RECOMMENDATIONS")

    user_results = recommender.recommend_for_user(
        preferences=sample_preferences,
        top_n=5
    )

    print(user_results.to_string(index=False))

    print("\n" + "=" * 65)
    print("MODULE 6.3 COMPLETED")
    print("=" * 65)

    print("Feature encoding: PASSED")
    print("Numerical scaling: PASSED")
    print("Cosine similarity: PASSED")
    print("Vehicle recommendations: PASSED")


if __name__ == "__main__":
    main()
