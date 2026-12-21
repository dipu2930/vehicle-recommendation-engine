
"""
VEHICLE RECOMMENDATION ENGINE
MODULE 6.2: USER PREFERENCE ENGINEERING

Responsibilities:
    1. Load the prepared recommendation catalogue.
    2. Define supported user preference fields.
    3. Separate hard constraints from soft preferences.
    4. Validate categorical preferences.
    5. Validate numerical preferences.
    6. Build structured user preference profiles.

This module does not generate recommendations.
That functionality will be implemented in Module 6.3.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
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
# SUPPORTED PREFERENCE FIELDS
# ============================================================

CATEGORICAL_FIELDS = {
    "make": "make",
    "fuel_type": "fuel-type",
    "body_style": "body-style",
    "drive_wheels": "drive-wheels",
    "num_of_doors": "num-of-doors",
    "num_of_cylinders": "num-of-cylinders",
    "engine_size_category": "engine_size_category",
}


NUMERICAL_FIELDS = {
    "budget_min": "dataset_price",
    "budget_max": "dataset_price",
    "engine_size_min": "engine-size",
    "engine_size_max": "engine-size",
    "horsepower_min": "horsepower",
    "horsepower_max": "horsepower",
    "average_mpg_min": "average_mpg",
    "average_mpg_max": "average_mpg",
}


MIN_MAX_PAIRS = [
    ("budget_min", "budget_max"),
    ("engine_size_min", "engine_size_max"),
    ("horsepower_min", "horsepower_max"),
    ("average_mpg_min", "average_mpg_max"),
]

SUPPORTED_FIELDS = (
    set(CATEGORICAL_FIELDS)
    | set(NUMERICAL_FIELDS)
)


# ============================================================
# PREFERENCE ENGINE
# ============================================================

class PreferenceEngine:
    """
    Validates and structures user vehicle preferences.
    """

    def __init__(self, catalogue_path=CATALOG_FILE):

        self.catalogue_path = Path(catalogue_path)

        self.catalogue = self._load_catalogue()

        self.allowed_options = self._get_allowed_options()

        self.numerical_ranges = self._get_numerical_ranges()

        logger.info(
            "Preference engine initialized with %d vehicles.",
            len(self.catalogue)
        )

    # --------------------------------------------------------
    # LOAD CATALOGUE
    # --------------------------------------------------------

    def _load_catalogue(self):

        if not self.catalogue_path.exists():
            raise FileNotFoundError(
                f"Recommendation catalogue not found: "
                f"{self.catalogue_path}"
            )

        df = pd.read_csv(self.catalogue_path)

        required_columns = (
            list(CATEGORICAL_FIELDS.values())
            + list(set(NUMERICAL_FIELDS.values()))
        )

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Catalogue is missing required columns: {missing}"
            )

        if df.empty:
            raise ValueError(
                "Recommendation catalogue is empty."
            )

        return df

    # --------------------------------------------------------
    # GET VALID CATEGORICAL OPTIONS
    # --------------------------------------------------------

    def _get_allowed_options(self):

        options = {}

        for preference, column in CATEGORICAL_FIELDS.items():

            values = (
                self.catalogue[column]
                .dropna()
                .astype(str)
                .str.strip()
                .str.lower()
                .unique()
                .tolist()
            )

            options[preference] = sorted(values)

        return options

    # --------------------------------------------------------
    # GET NUMERICAL RANGES
    # --------------------------------------------------------

    def _get_numerical_ranges(self):

        ranges = {}

        for preference, column in NUMERICAL_FIELDS.items():

            series = pd.to_numeric(
                self.catalogue[column],
                errors="coerce"
            ).dropna()

            if series.empty:
                ranges[preference] = {
                    "minimum": None,
                    "maximum": None
                }
            else:
                ranges[preference] = {
                    "minimum": float(series.min()),
                    "maximum": float(series.max())
                }

        return ranges

    # --------------------------------------------------------
    # VALIDATE PREFERENCE INPUT
    # --------------------------------------------------------

    def _validate_preference_section(
        self,
        preferences,
        section_name
    ):

        if not isinstance(preferences, dict):
            raise TypeError(
                f"{section_name} must be a dictionary."
            )

        validated = {}

        for key, value in preferences.items():

            if key not in SUPPORTED_FIELDS:
                raise ValueError(
                    f"Unsupported preference '{key}'. "
                    f"Supported fields: {sorted(SUPPORTED_FIELDS)}"
                )

            if value is None:
                continue

            # -----------------------------------------------
            # CATEGORICAL VALIDATION
            # -----------------------------------------------

            if key in CATEGORICAL_FIELDS:

                if not isinstance(value, str):
                    raise TypeError(
                        f"Preference '{key}' must be a string."
                    )

                normalized_value = value.strip().lower()

                valid_values = self.allowed_options[key]

                if normalized_value not in valid_values:
                    raise ValueError(
                        f"Invalid value '{value}' for '{key}'. "
                        f"Allowed values: {valid_values}"
                    )

                validated[key] = normalized_value

            # -----------------------------------------------
            # NUMERICAL VALIDATION
            # -----------------------------------------------

            elif key in NUMERICAL_FIELDS:

                if isinstance(value, bool):
                    raise TypeError(
                        f"Preference '{key}' must be numeric."
                    )

                try:
                    numeric_value = float(value)
                except (ValueError, TypeError):
                    raise TypeError(
                        f"Preference '{key}' must be numeric."
                    )

                if not np.isfinite(numeric_value):
                    raise ValueError(
                        f"Preference '{key}' must be finite."
                    )

                if numeric_value < 0:
                    raise ValueError(
                        f"Preference '{key}' cannot be negative."
                    )

                validated[key] = numeric_value

        # -----------------------------------------------
        # MINIMUM / MAXIMUM VALIDATION
        # -----------------------------------------------

        for minimum_key, maximum_key in MIN_MAX_PAIRS:

            minimum = validated.get(minimum_key)
            maximum = validated.get(maximum_key)

            if (
                minimum is not None
                and maximum is not None
                and minimum > maximum
            ):
                raise ValueError(
                    f"{minimum_key} cannot exceed {maximum_key}."
                )

        return validated

    # --------------------------------------------------------
    # BUILD USER PREFERENCE PROFILE
    # --------------------------------------------------------

    def create_preference_profile(
        self,
        hard_constraints=None,
        soft_preferences=None,
        user_id="USER_001"
    ):

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(
                "user_id must be a non-empty string."
            )

        hard_constraints = hard_constraints or {}
        soft_preferences = soft_preferences or {}

        hard = self._validate_preference_section(
            hard_constraints,
            "Hard constraints"
        )

        soft = self._validate_preference_section(
            soft_preferences,
            "Soft preferences"
        )

        overlapping_fields = set(hard) & set(soft)

        if overlapping_fields:
            raise ValueError(
                "A preference cannot be both hard and soft: "
                f"{sorted(overlapping_fields)}"
            )

        if not hard and not soft:
            raise ValueError(
                "At least one user preference must be provided."
            )

        profile = {
            "user_id": user_id.strip(),
            "hard_constraints": hard,
            "soft_preferences": soft,
            "preference_count": len(hard) + len(soft)
        }

        return profile

    # --------------------------------------------------------
    # DISPLAY SUPPORTED PREFERENCES
    # --------------------------------------------------------

    def display_supported_preferences(self):

        print("\n" + "=" * 65)
        print("SUPPORTED USER PREFERENCE OPTIONS")
        print("=" * 65)

        print("\nCATEGORICAL PREFERENCES")

        for field, values in self.allowed_options.items():

            print(f"\n{field}:")
            print("  " + ", ".join(values))

        print("\nNUMERICAL PREFERENCES")

        for field, limits in self.numerical_ranges.items():

            print(
                f"{field}: "
                f"{limits['minimum']} - {limits['maximum']}"
            )


# ============================================================
# SAMPLE USER PROFILES
# ============================================================

def create_sample_profiles(engine):

    # Sample 1: Budget-conscious diesel buyer

    budget_buyer = engine.create_preference_profile(

        user_id="USER_001",

        hard_constraints={
            "fuel_type": "diesel",
            "budget_max": 20000
        },

        soft_preferences={
            "body_style": "sedan",
            "average_mpg_min": 25
        }
    )

    # Sample 2: Performance-oriented buyer

    performance_buyer = engine.create_preference_profile(

        user_id="USER_002",

        hard_constraints={
            "budget_max": 30000,
            "drive_wheels": "rwd"
        },

        soft_preferences={
            "make": "bmw",
            "horsepower_min": 100,
            "engine_size_min": 150
        }
    )

    # Sample 3: Fuel-efficient buyer

    mileage_buyer = engine.create_preference_profile(

        user_id="USER_003",

        hard_constraints={
            "budget_max": 15000
        },

        soft_preferences={
            "fuel_type": "gas",
            "average_mpg_min": 30,
            "body_style": "hatchback"
        }
    )

    return [
        budget_buyer,
        performance_buyer,
        mileage_buyer
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VEHICLE RECOMMENDATION ENGINE")
    print("MODULE 6.2: USER PREFERENCE ENGINEERING")
    print("=" * 65)

    # Initialize preference engine

    logger.info("Loading recommendation catalogue...")

    engine = PreferenceEngine()

    print("\nCatalogue loaded successfully.")
    print(f"Available vehicles: {len(engine.catalogue)}")

    # Display supported options

    engine.display_supported_preferences()

    # Create sample profiles

    print("\n" + "=" * 65)
    print("SAMPLE USER PREFERENCE PROFILES")
    print("=" * 65)

    profiles = create_sample_profiles(engine)

    for profile in profiles:

        print(f"\nUser ID: {profile['user_id']}")

        print("Hard constraints:")
        for key, value in profile["hard_constraints"].items():
            print(f"  {key}: {value}")

        print("Soft preferences:")
        for key, value in profile["soft_preferences"].items():
            print(f"  {key}: {value}")

        print(
            f"Total preferences: {profile['preference_count']}"
        )

    print("\n" + "=" * 65)
    print("MODULE 6.2 COMPLETED")
    print("=" * 65)

    print("\nPreference validation: PASSED")
    print("Hard/soft separation: PASSED")
    print("Sample profiles: 3 created")
    print("\nNo existing models or datasets were modified.")


if __name__ == "__main__":
    main()
