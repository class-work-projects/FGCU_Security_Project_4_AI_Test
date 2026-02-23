# Getting Started Guide

This guide walks you through **installing the project**, **running each task**, and
understanding **how the three research tasks work together** as a unified
credit-card fraud-detection system.

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10 or later |
| pip | bundled with Python |

---

## 1. Install Dependencies

Clone the repository (if you haven't already) and install the required packages:

```bash
pip install -r requirements.txt
```

The project depends on:

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computing (array operations, FedAvg) |
| `pandas` | DataFrame handling for the dataset |
| `scikit-learn` | Logistic regression model and metrics |
| `pytest` | Running the test suite |

---

## 2. (Optional) Add the Real Dataset

By default the scripts generate a **10,000-row synthetic dataset** that mirrors
the real Kaggle dataset structure, so you can run everything without a Kaggle
account.

If you want to use the full **284,807-row real dataset**:

1. Create a free account at <https://www.kaggle.com>
2. Download `creditcard.csv` from
   <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
3. Place `creditcard.csv` in the `data/` folder

The scripts detect the file automatically and switch to the real data.

---

## 3. How the Three Tasks Work Together

The three research tasks model a **complete federated fraud-detection pipeline**:

```
┌─────────────────────────────────────────────────────────────────┐
│                      PIPELINE OVERVIEW                          │
│                                                                 │
│  Research Task 1          Research Task 2       Research Task 3 │
│  ─────────────────        ──────────────        ─────────────── │
│  Federated Learning  ───▶ Blockchain Trust ───▶ Digital Twin   │
│  (model training)         (model audit)         (live scoring)  │
└─────────────────────────────────────────────────────────────────┘
```

### Task 1 → Task 2 (model updates feed the blockchain)

Task 1 trains a local logistic-regression model at each bank and produces a
**model update** — the learned coefficients and performance metrics.
Task 2 takes those updates and stores a **cryptographic hash of the coefficients**
(`coef_hash`) and the metrics as an immutable record on the blockchain ledger.

In a production system the `get_update()` call from `BankModel` would be piped
directly into the `hash_model_coef()` + `ModelUpdateRecord` flow in Task 2,
giving an auditable, tamper-proof log of every training round:

```python
# Task 1 — train and extract update
bank = BankModel("Bank A")
bank.train(partition)
update = bank.get_update()          # {"bank_id", "coef", "intercept"}

# Task 2 — hash the coefficients and commit to ledger
from research_task_2.blockchain import hash_model_coef, ModelUpdateRecord
coef_hash = hash_model_coef(update["coef"])
record = ModelUpdateRecord(
    bank_id=update["bank_id"],
    round_number=1,
    coef_hash=coef_hash,
    metrics=bank.evaluate(test_df),
)
blockchain.add_record(record)
```

### Task 2 → system trust

The blockchain ledger provides **tamper evidence**: before the aggregated global
model is deployed, any participant can call `blockchain.is_valid()` to confirm
that none of the stored updates were modified after submission.  This mitigates
model-poisoning attacks where a malicious bank might try to manipulate the global
model by altering its uploaded weights.

### Task 1 → Task 3 (global model informs digital twin thresholds)

Task 1 produces a **global model** via Federated Averaging.  The global model's
decision boundary — what patterns constitute fraudulent behaviour — is what
the Digital Twin Layer in Task 3 emulates at the cardholder level.

Each `CardholderTwin` captures three behavioural signals that the global model
learned are predictive of fraud: **transaction amount deviation**, **geographic
distance from home**, and **time-of-day anomaly**.  The risk-score weights
(40 % amount, 40 % geo, 20 % time) and the Approved / Flagged / Blocked
thresholds in Task 3 are calibrated against the same features the Task 1 model
was trained on.

When a new transaction arrives, Task 3 provides an **instant, interpretable
risk score** without needing to call the full ML model, making it suitable for
real-time fraud screening.

### Complete system data flow

```
  ┌──────────────┐  local model   ┌──────────────────────────┐
  │  Bank A data │─────update────▶│                          │
  ├──────────────┤                │   Central Server         │
  │  Bank B data │─────update────▶│   (FedAvg aggregation)   │──▶ Global Model
  ├──────────────┤                │                          │         │
  │  Bank C data │─────update────▶│                          │         │
  └──────────────┘                └──────────────────────────┘         │
         │                                  │                          │
         │ coef_hash + metrics              │ audit trail              │ behavioural
         ▼                                  ▼                          ▼ insights
  ┌─────────────────────────────────────────────────┐   ┌─────────────────────┐
  │           Blockchain Ledger (Task 2)            │   │  Digital Twin Layer │
  │  Block 1: Bank A update (hash, metrics)         │   │  (Task 3)           │
  │  Block 2: Bank B update (hash, metrics)         │   │                     │
  │  Block 3: Bank C update (hash, metrics)         │   │  CardholderTwin ×N  │
  │  is_valid() → tamper detection                  │   │  risk scoring       │
  └─────────────────────────────────────────────────┘   │  what-if simulation │
                                                         └─────────────────────┘
```

---

## 4. Running the Tasks

All commands are run from the **repository root**.

### Task 1 — Federated Learning

```bash
python research_task_1/main.py
```

**What happens:**

1. The dataset is loaded (real CSV or synthetic fallback).
2. A 10 % held-out test set is split off; the remaining 90 % is divided into
   three equal bank partitions.
3. Each bank trains its own logistic-regression model and reports F1 Score,
   Accuracy, and Recall.
4. The server averages the three sets of weights (FedAvg) and evaluates the
   resulting global model on the held-out test set.

**Expected output (synthetic data):**

```
============================================================
  Step 1 – Load Dataset
============================================================
[data_loader] creditcard.csv not found – generating synthetic data.
  Total records : 10,000
  Legitimate    : 9,983
  Fraudulent    : 17

============================================================
  Step 2 – Partition Dataset into Three Banks (≈33 % each)
============================================================
  Bank A: 3,000 records  (fraud: 6)
  Bank B: 3,000 records  (fraud: 9)
  Bank C: 3,000 records  (fraud: 1)

============================================================
  Step 3 & 4 – Local Model Training & Evaluation
============================================================
  Bank A      Accuracy: 1.0000  |  F1 Score: 1.0000  |  Recall:   1.0000
  Bank B      Accuracy: 0.9990  |  F1 Score: 0.6667  |  Recall:   1.0000
  Bank C      Accuracy: 1.0000  |  F1 Score: 1.0000  |  Recall:   1.0000

============================================================
  Step 5 – Federated Averaging (Central Server Aggregation)
============================================================
  Global      Accuracy: 1.0000  |  F1 Score: 1.0000  |  Recall:   1.0000

  ✓ Research Task 1 complete.
```

> **Tip:** With the real Kaggle dataset the F1 scores will be lower (≈ 0.80–0.88)
> because it contains genuine class imbalance and overlapping feature distributions.

---

### Task 2 — Blockchain Simulation

```bash
python research_task_2/main.py
```

**What happens:**

1. A four-peer permissioned network (Bank A, Bank B, Bank C, Regulator) is
   initialised; a genesis block is created.
2. Three model-update records (coefficients hashed via SHA-256, plus metrics)
   are submitted and appended as blocks.  Each block requires endorsements from
   at least 2 of the 4 peers before it is accepted.
3. The full ledger is printed.
4. `is_valid()` confirms the chain is intact.
5. Block 2 is deliberately corrupted and `is_valid()` is called again — the
   hash mismatch is detected, demonstrating tamper resistance.

**Expected output (key sections):**

```
  Network peers : ['Peer-BankA', 'Peer-BankB', 'Peer-BankC', 'Peer-Regulator']
  Min endorsements required : 2
  Genesis block created.

  ✓ Block #1 added for Bank A  (hash: 80da1156dc3c7e6694b9…)
  ✓ Block #2 added for Bank B  (hash: fabe01d70b837f81c8eb…)
  ✓ Block #3 added for Bank C  (hash: 65edea42ee6805bd2cfc…)

  ✓ PASS  –  Chain is valid – no tampering detected.

  Tampering with Block #2 data (simulating model poisoning attack)…
  ✗ FAIL (tampering detected – chain is invalid)
  Detail: Block 2 hash mismatch: stored=fabe01d70b837f81… recomputed=eccff731584822b2…
```

---

### Task 3 — Digital Twin Layer

```bash
python research_task_3/main.py
```

**What happens:**

1. Three `CardholderTwin` profiles are registered (Fort Myers FL, New York NY,
   Austin TX) — each encoding typical spending amounts, home location, and
   active-hours window.
2. Normal transactions (local, in-region, normal amount) are evaluated — all
   produce **Approved**.
3. Suspicious transactions (overseas, off-hours, unusually large) are evaluated
   — results are **Flagged** or **Blocked**.
4. What-if adversarial scenarios are run for Cardholder CH-001 without
   modifying any live state.

**Expected output (key sections):**

```
  Registered  CH-001  |  avg_amount=$75  |  home=(26.6406, -81.8723)  |  radius=50 km
  Registered  CH-002  |  avg_amount=$350  |  home=(40.7128, -74.0060)  |  radius=200 km
  Registered  CH-003  |  avg_amount=$40  |  home=(30.2672, -97.7431)  |  radius=30 km

  ✓ CH-001 – local grocery $68              Risk: 0.0782  →  Approved
  ✓ CH-002 – NYC dinner $280                Risk: 0.0841  →  Approved
  ✓ CH-003 – Austin coffee $12              Risk: 0.1487  →  Approved

  ⚠ CH-001 – Miami purchase $95 @ 03:00     Risk: 0.4213  →  Flagged
  ✗ CH-001 – London purchase $420           Risk: 0.7996  →  Blocked
  ⚠ CH-003 – unusual $2,500 purchase        Risk: 0.4333  →  Flagged
  ✗ CH-002 – Tokyo ATM $4,000 @ 02:00       Risk: 0.9000  →  Blocked

  ✓ Baseline – normal local purchase        Risk: 0.0734  →  Approved
  ✗ Card cloning – remote location + huge amount  Risk: 0.9000  →  Blocked
```

---

## 5. Running the Test Suite

```bash
pytest tests/ -v
```

The suite covers unit tests for all three modules (data loading, federated
averaging, blockchain integrity, and digital twin scoring) and should pass
entirely without the real dataset.

---

## 6. Recommended Run Order

For the best end-to-end understanding, run the tasks in order:

```bash
# Step 1 – train local models and produce a global model via FedAvg
python research_task_1/main.py

# Step 2 – record and audit model updates on the blockchain
python research_task_2/main.py

# Step 3 – score live transactions using digital twin profiles
python research_task_3/main.py
```

Each script is independently runnable; however, running them in this order
mirrors the real-world pipeline where (1) models are trained, (2) their updates
are committed to an immutable ledger, and (3) the resulting global model powers
a real-time fraud-scoring layer.
