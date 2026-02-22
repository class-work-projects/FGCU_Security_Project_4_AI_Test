"""
tests/test_research_task_1.py
Tests for the Research Task 1 federated learning module.
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_1.data_loader import load_dataset, _generate_synthetic
from research_task_1.federated_learning import (
    BankModel,
    FederatedServer,
    partition_dataset,
)


# ---------------------------------------------------------------------------
# data_loader
# ---------------------------------------------------------------------------

class TestDataLoader:
    def test_synthetic_shape(self):
        df = _generate_synthetic(n_samples=500)
        assert len(df) == 500
        expected_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
        assert list(df.columns) == expected_cols

    def test_synthetic_class_column(self):
        df = _generate_synthetic(n_samples=1000)
        assert set(df["Class"].unique()).issubset({0, 1})

    def test_load_dataset_returns_dataframe(self):
        df = load_dataset()
        assert isinstance(df, pd.DataFrame)
        assert "Class" in df.columns
        assert len(df) > 0


# ---------------------------------------------------------------------------
# partition_dataset
# ---------------------------------------------------------------------------

class TestPartition:
    def test_three_partitions(self):
        df = _generate_synthetic(n_samples=300)
        parts = partition_dataset(df, n_banks=3)
        assert len(parts) == 3

    def test_total_rows_preserved(self):
        df = _generate_synthetic(n_samples=300)
        parts = partition_dataset(df, n_banks=3)
        assert sum(len(p) for p in parts) == len(df)

    def test_roughly_equal_size(self):
        df = _generate_synthetic(n_samples=300)
        parts = partition_dataset(df, n_banks=3)
        sizes = [len(p) for p in parts]
        assert max(sizes) - min(sizes) <= 1


# ---------------------------------------------------------------------------
# BankModel
# ---------------------------------------------------------------------------

class TestBankModel:
    def _make_df(self, n=200):
        return _generate_synthetic(n_samples=n)

    def test_train_and_evaluate(self):
        df = self._make_df()
        train, test = df.iloc[:150], df.iloc[150:]
        bank = BankModel("Test Bank")
        bank.train(train)
        metrics = bank.evaluate(test)
        assert set(metrics.keys()) == {"accuracy", "f1_score", "recall"}
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["f1_score"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0

    def test_get_update_after_training(self):
        df = self._make_df()
        bank = BankModel("Test Bank")
        bank.train(df)
        upd = bank.get_update()
        assert upd["bank_id"] == "Test Bank"
        assert "coef" in upd
        assert "intercept" in upd

    def test_get_update_before_training_raises(self):
        bank = BankModel("Untrained")
        with pytest.raises(RuntimeError):
            bank.get_update()


# ---------------------------------------------------------------------------
# FederatedServer
# ---------------------------------------------------------------------------

class TestFederatedServer:
    def _trained_banks(self):
        df = _generate_synthetic(n_samples=600, fraud_rate=0.10)
        parts = partition_dataset(df, n_banks=3)
        banks = []
        for i, part in enumerate(parts):
            b = BankModel(f"Bank {chr(65+i)}")
            b.train(part)
            banks.append(b)
        return banks, df.iloc[:100]

    def test_aggregate_produces_global_weights(self):
        banks, _ = self._trained_banks()
        updates = [b.get_update() for b in banks]
        server = FederatedServer()
        server.aggregate(updates)
        coef, intercept = server.get_global_model()
        assert coef is not None
        assert intercept is not None

    def test_global_model_evaluates(self):
        banks, test_df = self._trained_banks()
        updates = [b.get_update() for b in banks]
        server = FederatedServer()
        server.aggregate(updates)
        metrics = server.evaluate_global(banks, test_df)
        assert "accuracy" in metrics

    def test_get_global_before_aggregate_raises(self):
        server = FederatedServer()
        with pytest.raises(RuntimeError):
            server.get_global_model()
