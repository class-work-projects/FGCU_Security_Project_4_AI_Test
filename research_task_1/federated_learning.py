"""
federated_learning.py
---------------------
Implements the federated learning simulation described in the PowerPoint.

Steps:
  1. Partition the dataset into three equal subsets: Bank A, Bank B, Bank C
     (~33 % each), treating each as a separate institution.
  2. Each bank trains its own local logistic-regression fraud-detection model.
  3. Model performance is evaluated using F1 Score, Accuracy, and Recall.
  4. Model updates (coefficients) are aggregated on a central server using
     Federated Averaging (FedAvg) to produce a stronger global model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Data partitioning
# ---------------------------------------------------------------------------

def partition_dataset(df: pd.DataFrame, n_banks: int = 3) -> list[pd.DataFrame]:
    """Split *df* into *n_banks* equal-sized partitions (random shuffle first).

    Returns a list of DataFrames, one per bank.
    """
    shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    chunk = len(shuffled) // n_banks
    return [
        shuffled.iloc[i * chunk : (i + 1) * chunk if i < n_banks - 1 else len(shuffled)]
        for i in range(n_banks)
    ]


# ---------------------------------------------------------------------------
# Local bank model
# ---------------------------------------------------------------------------

class BankModel:
    """Logistic-regression fraud-detection model trained on one bank's data."""

    FEATURE_COLS: list[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]

    def __init__(self, bank_id: str) -> None:
        self.bank_id = bank_id
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # handle class imbalance
            random_state=42,
            solver="lbfgs",
        )
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    # ------------------------------------------------------------------
    def train(self, df: pd.DataFrame) -> None:
        """Train on *df* (must contain FEATURE_COLS and 'Class')."""
        X = self.scaler.fit_transform(df[self.FEATURE_COLS].values)
        y = df["Class"].values
        self.model.fit(X, y)
        # Cache coefficients for federated averaging
        self.coef_ = self.model.coef_.copy()
        self.intercept_ = self.model.intercept_.copy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(df[self.FEATURE_COLS].values)
        return self.model.predict(X)

    def evaluate(self, df: pd.DataFrame) -> dict[str, float]:
        """Return accuracy, F1, and recall on *df*."""
        y_true = df["Class"].values
        y_pred = self.predict(df)
        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
            "recall":   round(recall_score(y_true, y_pred, zero_division=0), 4),
        }

    def get_update(self) -> dict:
        """Return serialisable model update (weights + bias)."""
        if self.coef_ is None:
            raise RuntimeError(f"Bank {self.bank_id}: model has not been trained yet.")
        return {
            "bank_id":    self.bank_id,
            "coef":       self.coef_.tolist(),
            "intercept":  self.intercept_.tolist(),
        }


# ---------------------------------------------------------------------------
# Federated server – FedAvg aggregation
# ---------------------------------------------------------------------------

class FederatedServer:
    """Central aggregation server.

    Implements Federated Averaging (FedAvg): the global model weights are the
    element-wise mean of all local model weights.
    """

    def __init__(self) -> None:
        self.global_coef_: np.ndarray | None = None
        self.global_intercept_: np.ndarray | None = None
        self._round = 0

    def aggregate(self, updates: list[dict]) -> None:
        """Average model updates from all banks."""
        coefs = np.array([u["coef"] for u in updates])
        intercepts = np.array([u["intercept"] for u in updates])
        self.global_coef_ = coefs.mean(axis=0)
        self.global_intercept_ = intercepts.mean(axis=0)
        self._round += 1

    def get_global_model(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (coef, intercept) of the aggregated global model."""
        if self.global_coef_ is None:
            raise RuntimeError("No aggregation round has been completed yet.")
        return self.global_coef_, self.global_intercept_

    def evaluate_global(self, banks: list[BankModel], test_df: pd.DataFrame) -> dict[str, float]:
        """Push global weights to each bank's model and evaluate on *test_df*."""
        global_coef, global_intercept = self.get_global_model()
        # Temporarily inject global weights into the first bank's sklearn model
        # (banks share the same feature space / scaler is not part of FedAvg)
        proxy = banks[0]
        proxy.model.coef_ = global_coef
        proxy.model.intercept_ = global_intercept
        return proxy.evaluate(test_df)
