"""
main.py  –  Research Task 1
-----------------------------
Federated Learning for Credit Card Fraud Detection

Follows the experiment setup described in the PowerPoint (Slide 9):

  1. Load (or synthesise) the Credit Card Fraud Detection dataset.
  2. Partition the dataset into three equal subsets: Bank A, Bank B, Bank C.
  3. Each bank trains its own local logistic-regression model.
  4. Report F1 Score, Accuracy, and Recall for each bank.
  5. Perform one round of Federated Averaging and report the global model
     performance on a held-out test set.

Usage:
    python research_task_1/main.py
"""

import sys
import os

# Allow running from the repo root or from inside the research_task_1 folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_1.data_loader import load_dataset
from research_task_1.federated_learning import BankModel, FederatedServer, partition_dataset


def print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_metrics(label: str, metrics: dict) -> None:
    print(
        f"  {label:<10}  "
        f"Accuracy: {metrics['accuracy']:.4f}  |  "
        f"F1 Score: {metrics['f1_score']:.4f}  |  "
        f"Recall:   {metrics['recall']:.4f}"
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    print_section("Step 1 – Load Dataset")
    df = load_dataset()
    print(f"  Total records : {len(df):,}")
    print(f"  Legitimate    : {(df['Class'] == 0).sum():,}")
    print(f"  Fraudulent    : {(df['Class'] == 1).sum():,}")

    # ------------------------------------------------------------------
    # 2. Hold-out test split (10 %), then partition training data
    # ------------------------------------------------------------------
    print_section("Step 2 – Partition Dataset into Three Banks (≈33 % each)")

    test_df  = df.sample(frac=0.10, random_state=0)
    train_df = df.drop(test_df.index)

    partitions = partition_dataset(train_df, n_banks=3)
    bank_names = ["Bank A", "Bank B", "Bank C"]

    for name, part in zip(bank_names, partitions):
        fraud_count = (part["Class"] == 1).sum()
        print(f"  {name}: {len(part):,} records  (fraud: {fraud_count})")

    # ------------------------------------------------------------------
    # 3 & 4. Each bank trains locally and reports performance
    # ------------------------------------------------------------------
    print_section("Step 3 & 4 – Local Model Training & Evaluation")

    banks: list[BankModel] = []
    updates: list[dict] = []

    for name, part in zip(bank_names, partitions):
        bank = BankModel(bank_id=name)
        bank.train(part)
        metrics = bank.evaluate(test_df)
        print_metrics(name, metrics)
        banks.append(bank)
        updates.append(bank.get_update())

    # ------------------------------------------------------------------
    # 5. Federated Averaging – global model
    # ------------------------------------------------------------------
    print_section("Step 5 – Federated Averaging (Central Server Aggregation)")

    server = FederatedServer()
    server.aggregate(updates)
    global_metrics = server.evaluate_global(banks, test_df)
    print_metrics("Global", global_metrics)

    print("\n  ✓ Research Task 1 complete.\n")


if __name__ == "__main__":
    main()
