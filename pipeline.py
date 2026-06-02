"""
pipeline.py
-----------
End-to-end runner for the RetailTech purchase prediction project.
Executes Task 1 → Task 2 → Task 3 in sequence.

Usage
-----
    python pipeline.py
"""

from sklearn.model_selection import train_test_split

from src.task1_clean_data import load_raw_data, clean
from src.task2_feature_engineering import build_feature_set
from src.task3_model import train_model, predict


def run_pipeline(
    raw_data_path: str = "raw_customer_data.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:

    # ── Task 1: Clean ────────────────────────────────────────────────────────
    print("=" * 60)
    print("TASK 1 — Data Cleaning")
    print("=" * 60)
    raw_df = load_raw_data(raw_data_path)
    clean_data = clean(raw_df)
    print(clean_data.info())

    # ── Task 2: Feature Engineering ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TASK 2 — Feature Engineering")
    print("=" * 60)
    model_feature_set = build_feature_set(clean_data)
    print(f"Feature set shape : {model_feature_set.shape}")
    print(f"Columns           : {list(model_feature_set.columns)}")

    # Persist train/val splits consumed by Task 3
    train_df, val_df = train_test_split(
        model_feature_set, test_size=test_size, random_state=random_state
    )
    train_df.to_csv("input_model_features.csv", index=False)
    val_df.to_csv("validation_features.csv", index=False)

    # ── Task 3: Model Training & Inference ───────────────────────────────────
    print("\n" + "=" * 60)
    print("TASK 3 — Model Training & Inference")
    print("=" * 60)
    purchase_model, feature_columns = train_model()
    validation_predictions = predict(purchase_model, feature_columns)

    print("\n=== Validation Predictions — Head ===")
    print(validation_predictions.head())

    validation_predictions.to_csv("validation_predictions.csv", index=False)
    print("\nPipeline complete. Output → validation_predictions.csv")


if __name__ == "__main__":
    run_pipeline()
