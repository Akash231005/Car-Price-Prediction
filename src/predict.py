"""
predict.py
----------
Loads the saved best model (models/model.pkl) and feature column list
(models/feature_columns.pkl) and predicts the selling price for one or
more used cars described by their raw attributes.

Run directly for a demo on 5 sample cars:
    python src/predict.py
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")


def load_artifacts():
    """Load the trained model and the feature column list it expects."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run `python src/train.py` first to train and save a model."
        )
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, feature_columns


def predict_car_price(vehicle_age, km_driven, seller_type, fuel_type,
                       transmission_type, mileage, engine, max_power, seats,
                       model=None, feature_columns=None):
    """
    Predict the selling price (in INR) of a used car.

    Parameters
    ----------
    vehicle_age        : int   — age of the car in years
    km_driven          : int   — total kilometres driven
    seller_type        : str   — 'Individual', 'Dealer', or 'Trustmark Dealer'
    fuel_type          : str   — 'Petrol', 'Diesel', 'CNG', 'LPG', or 'Electric'
    transmission_type  : str   — 'Manual' or 'Automatic'
    mileage            : float — fuel efficiency in kmpl
    engine             : float — engine displacement in cc
    max_power          : float — max power output in bhp
    seats              : int   — number of seats
    model, feature_columns : optional pre-loaded artifacts (avoids reloading from disk
                              on every call when predicting in bulk)

    Returns
    -------
    float — predicted selling price in INR
    """
    if model is None or feature_columns is None:
        model, feature_columns = load_artifacts()

    # Build a single-row raw DataFrame matching the training schema
    raw = pd.DataFrame([{
        "vehicle_age": vehicle_age,
        "km_driven": km_driven,
        "seller_type": seller_type,
        "fuel_type": fuel_type,
        "transmission_type": transmission_type,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
    }])

    # One-hot encode the same way training data was encoded
    encoded = pd.get_dummies(raw, dtype=float)

    # Align columns to exactly match what the model was trained on —
    # any one-hot column not present in this single row (e.g. fuel_type_CNG)
    # gets filled with 0; columns are reordered to match feature_columns.
    encoded = encoded.reindex(columns=feature_columns, fill_value=0.0)

    prediction = model.predict(encoded)[0]
    return prediction


def run_sample_predictions():
    """Demo: predict prices for 5 representative sample cars."""
    model, feature_columns = load_artifacts()

    sample_cars = [
        {
            "description": "Diesel SUV — 2 yrs old, low mileage",
            "vehicle_age": 2, "km_driven": 18000, "seller_type": "Dealer",
            "fuel_type": "Diesel", "transmission_type": "Manual",
            "mileage": 15.0, "engine": 2496, "max_power": 140.0, "seats": 5,
        },
        {
            "description": "Hatchback Petrol — 5 yrs old, moderate use",
            "vehicle_age": 5, "km_driven": 60000, "seller_type": "Individual",
            "fuel_type": "Petrol", "transmission_type": "Manual",
            "mileage": 19.0, "engine": 1197, "max_power": 80.0, "seats": 5,
        },
        {
            "description": "Entry-level Petrol — 9 yrs old, high km",
            "vehicle_age": 9, "km_driven": 120000, "seller_type": "Individual",
            "fuel_type": "Petrol", "transmission_type": "Manual",
            "mileage": 20.0, "engine": 796, "max_power": 46.0, "seats": 5,
        },
        {
            "description": "Electric Car — 1 yr old, very low km",
            "vehicle_age": 1, "km_driven": 10000, "seller_type": "Trustmark Dealer",
            "fuel_type": "Electric", "transmission_type": "Automatic",
            "mileage": 0.0, "engine": 0, "max_power": 300.0, "seats": 5,
        },
        {
            "description": "Diesel 7-seater — 8 yrs old, high km",
            "vehicle_age": 8, "km_driven": 90000, "seller_type": "Dealer",
            "fuel_type": "Diesel", "transmission_type": "Manual",
            "mileage": 13.0, "engine": 2982, "max_power": 150.0, "seats": 7,
        },
    ]

    print("=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)
    for car in sample_cars:
        desc = car.pop("description")
        price = predict_car_price(**car, model=model, feature_columns=feature_columns)
        print(f"\n{desc}")
        print(f"  Inputs: {car}")
        print(f"  Predicted Selling Price: Rs.{price:,.0f}")


if __name__ == "__main__":
    run_sample_predictions()
