
from pathlib import Path
from datetime import datetime
import json
import warnings

import joblib
import numpy as np
import pandas as pd


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_automobile_price_model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "automobile_clean.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "predictions"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = REPORT_DIR / "prediction_history.csv"


# ==========================================================
# 2. VEHICLE INPUT SCHEMA
# ==========================================================

NUMERIC_FIELDS = [
    "symboling",
    "normalized-losses",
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
]

CATEGORICAL_FIELDS = [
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
]

ALL_FIELDS = NUMERIC_FIELDS + CATEGORICAL_FIELDS


# ==========================================================
# 3. MODEL CLASS
# ==========================================================

class AutomobilePricePredictor:

    def __init__(self, model_path=MODEL_PATH):

        self.model_path = Path(model_path)

        self.model = None

        self.reference_data = None

        self.load_model()

        self.load_reference_data()


    # ------------------------------------------------------
    # LOAD MODEL
    # ------------------------------------------------------

    def load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"Champion model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

        if not hasattr(self.model, "predict"):

            raise ValueError(
                "Loaded model does not support prediction."
            )

        print("Champion automobile price model loaded.")


    # ------------------------------------------------------
    # LOAD REFERENCE DATA
    # ------------------------------------------------------

    def load_reference_data(self):

        if not DATA_PATH.exists():

            raise FileNotFoundError(
                f"Reference dataset not found: {DATA_PATH}"
            )

        df = pd.read_csv(DATA_PATH)

        self.reference_data = df

        print("Reference dataset loaded.")


    # ------------------------------------------------------
    # VALIDATE INPUT
    # ------------------------------------------------------

    def validate_input(self, vehicle):

        if not isinstance(vehicle, dict):

            raise TypeError(
                "Vehicle input must be a dictionary."
            )

        missing_fields = [
            field for field in ALL_FIELDS
            if field not in vehicle
        ]

        if missing_fields:

            raise ValueError(
                f"Missing fields: {missing_fields}"
            )

        cleaned = {}

        for field in NUMERIC_FIELDS:

            try:

                value = float(vehicle[field])

            except (TypeError, ValueError):

                raise ValueError(
                    f"{field} must be numeric."
                )

            if not np.isfinite(value):

                raise ValueError(
                    f"{field} must be a finite number."
                )

            if value < 0:

                raise ValueError(
                    f"{field} cannot be negative."
                )

            cleaned[field] = value

        for field in CATEGORICAL_FIELDS:

            value = vehicle[field]

            if not isinstance(value, str):

                raise ValueError(
                    f"{field} must be a string."
                )

            value = value.strip().lower()

            if not value:

                raise ValueError(
                    f"{field} cannot be empty."
                )

            cleaned[field] = value

        if cleaned["curb-weight"] <= 0:

            raise ValueError(
                "curb-weight must be greater than zero."
            )

        if cleaned["horsepower"] <= 0:

            raise ValueError(
                "horsepower must be greater than zero."
            )

        if cleaned["engine-size"] <= 0:

            raise ValueError(
                "engine-size must be greater than zero."
            )

        if cleaned["wheel-base"] <= 0:

            raise ValueError(
                "wheel-base must be greater than zero."
            )

        if cleaned["width"] <= 0 or cleaned["length"] <= 0:

            raise ValueError(
                "Vehicle width and length must be positive."
            )

        if cleaned["city-mpg"] <= 0 or cleaned["highway-mpg"] <= 0:

            raise ValueError(
                "Mileage values must be greater than zero."
            )

        if cleaned["compression-ratio"] <= 0:

            raise ValueError(
                "Compression ratio must be greater than zero."
            )

        if cleaned["bore"] <= 0 or cleaned["stroke"] <= 0:

            raise ValueError(
                "Bore and stroke must be greater than zero."
            )

        if cleaned["peak-rpm"] <= 0:

            raise ValueError(
                "Peak RPM must be greater than zero."
            )

        if cleaned["num-of-doors"] not in ["two", "four"]:

            raise ValueError(
                "num-of-doors must be 'two' or 'four'."
            )

        return cleaned


    # ------------------------------------------------------
    # FEATURE ENGINEERING
    # ------------------------------------------------------

    def engineer_features(self, vehicle):

        vehicle = vehicle.copy()

        vehicle["power_to_weight_ratio"] = (
            vehicle["horsepower"]
            / vehicle["curb-weight"]
        )

        return vehicle


    # ------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------

    def predict(self, vehicle):

        cleaned = self.validate_input(vehicle)

        engineered = self.engineer_features(cleaned)

        input_df = pd.DataFrame(
            [engineered]
        )

        input_df = input_df[ALL_FIELDS + [
            "power_to_weight_ratio"
        ]]

        prediction = float(
            self.model.predict(input_df)[0]
        )

        if not np.isfinite(prediction):

            raise RuntimeError(
                "Model generated an invalid prediction."
            )

        result = {
            "manufacturer": cleaned["make"],
            "predicted_price": round(prediction, 2),
            "currency": "dataset price units",
            "model": "Original Gradient Boosting Champion",
            "prediction_timestamp": datetime.now().isoformat(
                timespec="seconds"
            )
        }

        self.save_prediction(
            cleaned,
            result
        )

        return result


    # ------------------------------------------------------
    # SAVE PREDICTION HISTORY
    # ------------------------------------------------------

    def save_prediction(self, vehicle, result):

        record = {
            **vehicle,
            "predicted_price": result["predicted_price"],
            "model": result["model"],
            "prediction_timestamp": result[
                "prediction_timestamp"
            ]
        }

        history_df = pd.DataFrame([record])

        if HISTORY_PATH.exists():

            history_df.to_csv(
                HISTORY_PATH,
                mode="a",
                header=False,
                index=False
            )

        else:

            history_df.to_csv(
                HISTORY_PATH,
                index=False
            )


    # ------------------------------------------------------
    # DISPLAY PREDICTION
    # ------------------------------------------------------

    @staticmethod
    def display_result(result):

        print("\n" + "=" * 60)
        print("AUTOMOBILE PRICE PREDICTION RESULT")
        print("=" * 60)

        print(
            f"Manufacturer: {result['manufacturer']}"
        )

        print(
            f"Estimated Price: {result['predicted_price']:.2f}"
        )

        print(
            f"Currency: {result['currency']}"
        )

        print(
            f"Model: {result['model']}"
        )

        print(
            f"Timestamp: {result['prediction_timestamp']}"
        )

        print("=" * 60)


# ==========================================================
# 4. SAMPLE VEHICLE
# ==========================================================

SAMPLE_VEHICLE = {

    "symboling": 0,
    "normalized-losses": 120,

    "make": "toyota",
    "fuel-type": "gas",
    "aspiration": "std",
    "num-of-doors": "four",
    "body-style": "sedan",
    "drive-wheels": "fwd",
    "engine-location": "front",

    "wheel-base": 100.0,
    "length": 175.0,
    "width": 66.0,
    "height": 54.0,
    "curb-weight": 2500,

    "engine-type": "ohc",
    "num-of-cylinders": "four",
    "engine-size": 120,

    "fuel-system": "mpfi",
    "bore": 3.2,
    "stroke": 3.4,
    "compression-ratio": 9.0,
    "horsepower": 90,
    "peak-rpm": 5500,
    "city-mpg": 30,
    "highway-mpg": 35
}


# ==========================================================
# 5. MAIN EXECUTION
# ==========================================================

def main():

    print("\n" + "=" * 60)
    print("AUTOMOBILE PRICE PREDICTION SYSTEM")
    print("MODULE 5.9: PRODUCTION PREDICTION INTERFACE")
    print("=" * 60)

    predictor = AutomobilePricePredictor()

    print("\nRunning sample vehicle prediction...")

    result = predictor.predict(
        SAMPLE_VEHICLE
    )

    predictor.display_result(result)

    print("\nPrediction history saved at:")
    print(HISTORY_PATH)

    print("\nMODULE 5.9 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()
