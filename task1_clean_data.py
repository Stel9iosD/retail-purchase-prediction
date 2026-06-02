"""
Task 1: Data Cleaning
---------------------
Loads raw_customer_data.csv, handles missing values per column-specific
rules, enforces correct dtypes, and exposes the result as `clean_data`.
"""

import pandas as pd
import numpy as np


def load_raw_data(path: str = "raw_customer_data.csv") -> pd.DataFrame:
    """Load raw customer session data from CSV."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning rules defined in the project spec.

    Rules
    -----
    time_spent    : fill NaN with median (float)
    pages_viewed  : fill NaN with mean, cast to int
    basket_value  : fill NaN with 0 (float)
    device_type   : fill NaN with "Unknown" (str)
    customer_type : fill NaN with "New" (str)
    purchase      : cast to int (no NaN expected)
    customer_id   : cast to int (no NaN expected)
    """
    df = df.copy()

    # Numerical imputation
    df["time_spent"] = df["time_spent"].fillna(df["time_spent"].median())
    df["pages_viewed"] = df["pages_viewed"].fillna(df["pages_viewed"].mean())
    df["basket_value"] = df["basket_value"].fillna(0)

    # Categorical imputation
    df["device_type"] = df["device_type"].fillna("Unknown")
    df["customer_type"] = df["customer_type"].fillna("New")

    # Dtype enforcement
    df["customer_id"] = df["customer_id"].astype(int)
    df["time_spent"] = df["time_spent"].astype(float)
    df["pages_viewed"] = df["pages_viewed"].astype(int)
    df["basket_value"] = df["basket_value"].astype(float)
    df["device_type"] = df["device_type"].astype(str)
    df["customer_type"] = df["customer_type"].astype(str)
    df["purchase"] = df["purchase"].astype(int)

    return df


if __name__ == "__main__":
    raw_df = load_raw_data()
    clean_data = clean(raw_df)

    print("=== Cleaned Data — Head ===")
    print(clean_data.head())
    print("\n=== Cleaned Data — Info ===")
    clean_data.info()

    clean_data.to_csv("model_data.csv", index=False)
    print("\nSaved → model_data.csv")
