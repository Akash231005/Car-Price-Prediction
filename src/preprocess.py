"""
preprocess.py
--------------
Loads the raw CarDekho Excel dataset, cleans it, engineers features
(one-hot encoding), splits into train/test sets, and writes the
processed CSVs to data/processed/ so train.py and predict.py can
reuse them without repeating this work.

Run directly:
    python src/preprocess.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "cardekho_used_car_dataset.csv.xlsx")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def load_raw_data(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw Excel dataset and drop the auto-generated index column."""
    df = pd.read_excel(path)
    df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic data-quality pass.

    The CarDekho export used here is already pre-cleaned (no missing
    values, mileage/engine/max_power already numeric). We still guard
    against duplicates and any stray nulls so the pipeline is safe to
    rerun on a fresh/updated export.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} duplicate rows.")

    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print("Missing values found, dropping affected rows:")
        print(null_counts[null_counts > 0])
        df = df.dropna().reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame):
    """
    Drop high-cardinality text columns (car_name, brand, model) and
    one-hot encode the remaining categorical columns
    (seller_type, fuel_type, transmission_type).

    Returns
    -------
    X : pd.DataFrame  feature matrix
    y : pd.Series     target (selling_price)
    feature_columns : list  column order required at inference time
    """
    df_model = df.copy()
    df_model.drop(labels=["car_name", "brand", "model"], axis=1, inplace=True, errors="ignore")

    df_model = pd.get_dummies(df_model, dtype=float)

    X = df_model.drop("selling_price", axis=1)
    y = df_model["selling_price"]

    feature_columns = X.columns.tolist()
    return X, y, feature_columns


def split_and_save(X: pd.DataFrame, y: pd.Series, feature_columns: list,
                    test_size: float = 0.2, random_state: int = 42):
    """80/20 train-test split; persist processed CSVs + feature column list."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    X_train.to_csv(os.path.join(PROCESSED_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DIR, "y_test.csv"), index=False)

    joblib.dump(feature_columns, os.path.join(MODELS_DIR, "feature_columns.pkl"))

    print(f"Train set: {X_train.shape},  Test set: {X_test.shape}")
    print(f"Saved processed CSVs to {PROCESSED_DIR}")
    print(f"Saved feature_columns.pkl ({len(feature_columns)} features) to {MODELS_DIR}")

    return X_train, X_test, y_train, y_test


def run_pipeline():
    print("Loading raw data...")
    df = load_raw_data()
    print(f"Raw shape: {df.shape}")

    print("\nCleaning data...")
    df = clean_data(df)

    # Save a cleaned, un-encoded copy too (useful for EDA / reporting)
    df.to_csv(os.path.join(PROCESSED_DIR, "cleaned_data.csv"), index=False)

    print("\nEngineering features (drop text cols, one-hot encode)...")
    X, y, feature_columns = engineer_features(df)
    print(f"Feature matrix shape: {X.shape}")

    print("\nSplitting train/test and saving...")
    return split_and_save(X, y, feature_columns)


if __name__ == "__main__":
    run_pipeline()
