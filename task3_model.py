"""
Task 3: Neural Network Training & Inference
--------------------------------------------
Defines, trains, and evaluates a binary classification network in PyTorch.
Output:
  - purchase_model  : trained PurchasePredictorNet instance
  - validation_predictions : DataFrame with columns [customer_id, purchase]
"""

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------------------
# Model Definition
# ---------------------------------------------------------------------------

class PurchasePredictorNet(nn.Module):
    """
    Shallow fully-connected binary classifier.

    Architecture
    ------------
    Input → Linear(input_size, 8) → ReLU → Linear(8, 1) → Sigmoid
    """

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(input_size, 8)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.sigmoid(x)
        return x


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

FEATURE_EXCLUDE = ["customer_id", "purchase"]
NUM_EPOCHS = 250
LEARNING_RATE = 0.01
LOG_EVERY = 50


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]


def train_model(
    train_path: str = "input_model_features.csv",
    num_epochs: int = NUM_EPOCHS,
    lr: float = LEARNING_RATE,
) -> tuple[PurchasePredictorNet, list[str]]:
    """
    Load training data, instantiate model, run training loop.

    Returns
    -------
    purchase_model : trained PurchasePredictorNet
    feature_columns : list of feature column names (required for inference)
    """
    train_data = pd.read_csv(train_path)
    feature_columns = get_feature_columns(train_data)

    X_train = torch.tensor(
        train_data[feature_columns].values, dtype=torch.float32
    )
    y_train = torch.tensor(
        train_data["purchase"].values, dtype=torch.float32
    ).view(-1, 1)

    purchase_model = PurchasePredictorNet(input_size=X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(purchase_model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        purchase_model.train()
        outputs = purchase_model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % LOG_EVERY == 0:
            print(f"Epoch [{epoch}/{num_epochs}]  Loss: {loss.item():.4f}")

    return purchase_model, feature_columns


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(
    purchase_model: PurchasePredictorNet,
    feature_columns: list[str],
    val_path: str = "validation_features.csv",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Generate binary purchase predictions on the validation set.

    Parameters
    ----------
    purchase_model  : trained model
    feature_columns : must match columns used during training
    val_path        : path to validation CSV
    threshold       : classification cutoff (default 0.5)

    Returns
    -------
    pd.DataFrame with columns [customer_id, purchase]
    """
    val_data = pd.read_csv(val_path)
    customer_ids = val_data["customer_id"]

    X_val = torch.tensor(
        val_data[feature_columns].values, dtype=torch.float32
    )

    purchase_model.eval()
    with torch.no_grad():
        raw_predictions = purchase_model(X_val)

    predicted_classes = (raw_predictions > threshold).int()

    return pd.DataFrame(
        {
            "customer_id": customer_ids.values,
            "purchase": predicted_classes.numpy().flatten(),
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    purchase_model, feature_columns = train_model()

    validation_predictions = predict(purchase_model, feature_columns)

    print("\n=== Validation Predictions — Head ===")
    print(validation_predictions.head())
    print(f"\nShape: {validation_predictions.shape}")

    validation_predictions.to_csv("validation_predictions.csv", index=False)
    print("\nSaved → validation_predictions.csv")
