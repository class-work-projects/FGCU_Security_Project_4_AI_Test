"""
data_loader.py
--------------
Loads the Credit Card Fraud Detection dataset.

If `data/creditcard.csv` is present (downloaded from Kaggle), it is used
directly.  Otherwise a synthetic dataset that mirrors the real dataset's
structure is generated so that all scripts can run without a Kaggle account.
"""

import os
import numpy as np
import pandas as pd


# Path to the real Kaggle CSV (relative to the repo root)
_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")

# Reproducible seed for synthetic generation
_SEED = 42


def load_dataset() -> pd.DataFrame:
    """Return the credit-card fraud dataset as a DataFrame.

    Columns: Time, V1..V28, Amount, Class  (Class 0=legit, 1=fraud)
    """
    if os.path.exists(_CSV_PATH):
        print(f"[data_loader] Loading real dataset from {_CSV_PATH}")
        return pd.read_csv(_CSV_PATH)

    print("[data_loader] creditcard.csv not found – generating synthetic data.")
    return _generate_synthetic()


def _generate_synthetic(n_samples: int = 10_000, fraud_rate: float = 0.0017) -> pd.DataFrame:
    """Generate a synthetic dataset that mimics the Kaggle structure."""
    rng = np.random.default_rng(_SEED)

    n_fraud = max(1, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    def _make_rows(n: int, label: int) -> np.ndarray:
        pca_features = rng.normal(loc=(0.0 if label == 0 else 1.5), scale=1.5, size=(n, 28))
        time_col = rng.uniform(0, 172_800, (n, 1))
        amount_col = rng.exponential(scale=(88 if label == 0 else 320), size=(n, 1))
        class_col = np.full((n, 1), label)
        return np.hstack([time_col, pca_features, amount_col, class_col])

    data = np.vstack([_make_rows(n_legit, 0), _make_rows(n_fraud, 1)])
    rng.shuffle(data)

    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = pd.DataFrame(data, columns=cols)
    df["Class"] = df["Class"].astype(int)
    return df
