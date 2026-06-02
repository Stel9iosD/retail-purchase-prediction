"""
Task 2: Feature Engineering
----------------------------
Loads model_data.csv, scales numerical features to [0, 1] with MinMaxScaler,
and one-hot encodes categorical features.
Output DataFrame: `model_feature_set`
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler


NUMERICAL_FEATURES = ["time_spent", "pages_viewed", "basket_value"]
CATEGORICAL_FEATURES = ["device_type", "customer_type"]


def load_model_data(path: str = "model_data.csv") -> pd.DataFrame:
    """Load pre-cleaned data."""
    return pd.read_csv(path)


def build_feature_set(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw cleaned data into model-ready features.

    Steps
    -----
    1. MinMax-scale numerical features to [0, 1].
    2. One-hot encode categorical features with prefix format
       `variable_name_category_name` (e.g. device_type_Desktop).
    3. Drop original categorical columns (handled by pd.get_dummies).

    Parameters
    ----------
    df : pd.DataFrame
        Output of task1_clean_data.clean().

    Returns
    -------
    pd.DataFrame
        Feature set ready for neural network ingestion.
    """
    df = df.copy()

    # --- Scale numerical features ---
    scaler = MinMaxScaler()
    df[NUMERICAL_FEATURES] = scaler.fit_transform(df[NUMERICAL_FEATURES])

    # --- One-hot encode categorical features ---
    # pd.get_dummies drops original columns and uses col_value naming by default
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES)

    return df


if __name__ == "__main__":
    model_data = load_model_data()
    model_feature_set = build_feature_set(model_data)

    print("=== Feature Set — Head ===")
    print(model_feature_set.head())
    print("\n=== Feature Set — Columns ===")
    print(list(model_feature_set.columns))

    # Persist splits for Task 3
    from sklearn.model_selection import train_test_split

    train, val = train_test_split(model_feature_set, test_size=0.2, random_state=42)
    train.to_csv("input_model_features.csv", index=False)
    val.to_csv("validation_features.csv", index=False)
    print("\nSaved → input_model_features.csv, validation_features.csv")
