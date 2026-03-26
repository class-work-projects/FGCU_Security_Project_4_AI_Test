# Federated Learning for Credit Card Fraud Detection

**FGCU Cyber Project — AI Test**

This project implements the system described in the course PowerPoint
(*Project 4 – CCFD_Presentation.pptx*).  It demonstrates how **federated
learning**, **blockchain**, and **digital twin** concepts can be combined to
detect credit-card fraud while preserving each institution's data privacy.

---

## Overview

Credit card fraud costs financial institutions billions of dollars annually.
Fraud patterns identified at one institution may not appear at others, creating
vulnerability to new and emerging threats.

**Proposed solution:** a federated learning system where:

* Each institution trains its own local model on **private data**.
* Only **model updates** (not raw data) are shared.
* Updates are **aggregated** on a central server.
* All institutions benefit from a stronger, collaboratively trained **global model**.

---

## System Architecture

```
┌──────────────┐   model updates   ┌─────────────────────┐
│  Bank A      │──────────────────▶│                     │
│  (local LR)  │◀──────────────────│  Central Server     │
└──────────────┘   global model    │  (FedAvg)           │
                                   │                     │
┌──────────────┐   model updates   │  + Blockchain Layer │
│  Bank B      │──────────────────▶│    (Hyperledger     │
│  (local LR)  │◀──────────────────│     Fabric sim.)    │
└──────────────┘                   │                     │
                                   │  + Digital Twin     │
┌──────────────┐   model updates   │    Layer            │
│  Bank C      │──────────────────▶│                     │
│  (local LR)  │◀──────────────────└─────────────────────┘
└──────────────┘
```

### Blockchain Trust Layer
* **Peer Network:** Participating banks act as blockchain peers in a permissioned
  network (Hyperledger Fabric simulation).
* **Verification:** Cryptographic signatures and hashes ensure update integrity
  before aggregation.
* **Security:** Mitigates model poisoning and weight manipulation by enforcing
  endorsement policies.

### Digital Twin Layer
* **Behavioral Modeling:** Creates virtual replicas of cardholders to model
  spending frequency and geolocation patterns.
* **Simulation:** Supports "what-if" scenarios for adversarial behavior and
  security testing without affecting live systems.
* **Interpretability:** Provides risk scores and decision cues
  (Approved / Flagged / Blocked) for analysts.

---

## Project Structure

```
.
├── requirements.txt
├── data/
│   └── README.md               ← Dataset download instructions
├── research_task_1/
│   ├── data_loader.py          ← Loads real or synthetic dataset
│   ├── federated_learning.py   ← BankModel, FederatedServer, FedAvg
│   └── main.py                 ← Run Research Task 1
├── research_task_2/
│   ├── blockchain.py           ← Block, Blockchain, Peer, ModelUpdateRecord
│   └── main.py                 ← Run Research Task 2
└── research_task_3/
    ├── digital_twin.py         ← CardholderTwin, DigitalTwinLayer, make_decision
    └── main.py                 ← Run Research Task 3
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Add the real dataset

Download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it
in the `data/` folder.  If the file is absent, the scripts automatically
generate a synthetic dataset with the same structure.

### 2b. (Optional) Configure startup remote peers

Create or edit `remote_peers.json` in the project root:

```json
{
  "startup_nodes": [
    "http://localhost:6000"
  ]
}
```

When `app.py` starts, it auto-connects to these nodes and asks each connected
node for known peers (`GET /peers`) to auto-discover additional online nodes.

### 3. Run Research Task 1 — Federated Learning

```bash
python research_task_1/main.py
```

**What it does:**

1. Loads / synthesises the Credit Card Fraud Detection dataset.
2. Partitions it into three equal subsets (**Bank A**, **Bank B**, **Bank C**).
3. Each bank trains a local **logistic regression** model.
4. Reports **F1 Score**, **Accuracy**, and **Recall** for each bank.
5. Performs **Federated Averaging** and reports global model performance.

### 4. Run Research Task 2 — Blockchain Simulation

```bash
python research_task_2/main.py
```

**What it does:**

1. Initialises a permissioned peer network (Hyperledger Fabric simulation).
2. Simulates three banks submitting model update records to the ledger.
3. Prints the full blockchain ledger.
4. Validates chain integrity (**tamper detection**).
5. Deliberately corrupts a block and re-validates — demonstrating that
   cryptographic hashing catches the modification.

### 5. Run Research Task 3 — Digital Twin Layer

```bash
python research_task_3/main.py
```

**What it does:**

1. Registers three **CardholderTwin** profiles, each capturing typical
   spending amounts, geolocation home region, and active-hours window.
2. Evaluates a set of **normal transactions** — all produce *Approved*.
3. Evaluates **suspicious transactions** (overseas use, unusual amounts,
   off-hours activity) — results in *Flagged* or *Blocked*.
4. Runs **what-if adversarial scenarios** (card cloning, overseas card use,
   sudden high-value purchase) without modifying any live state.
5. Prints risk scores and analyst decision cues for every transaction.

---

## Research Task 1 — Experiment Details

| Step | Description |
|------|-------------|
| Dataset | Kaggle Credit Card Fraud Detection (or synthetic fallback) |
| Partition | Three equal subsets ≈ 33 % each |
| Model | Logistic Regression (`class_weight="balanced"`) |
| Metrics | F1 Score, Accuracy, Recall |
| Aggregation | Federated Averaging (FedAvg) |

## Research Task 2 — Blockchain Details

| Feature | Implementation |
|---------|---------------|
| Ledger | SHA-256 hash-linked blocks |
| Endorsement | Minimum 2 of 4 peers must sign each block |
| Tamper detection | Re-hash on validation reveals any modification |
| Stored data | bank_id, round_number, coef_hash, metrics, timestamp |

## Research Task 3 — Digital Twin Details

| Feature | Implementation |
|---------|---------------|
| Behavioral Modeling | CardholderTwin stores avg/std amount, home lat/lon, typical radius, active hours |
| Geo scoring | Haversine great-circle distance vs cardholder's typical radius |
| Amount scoring | Sigmoid function of z-score deviation from baseline amount |
| Time scoring | Binary penalty when transaction falls outside typical active hours |
| Risk combination | Weighted sum: 40 % amount + 40 % geo + 20 % time |
| Decision cues | Approved (< 0.40) / Flagged (0.40–0.75) / Blocked (≥ 0.75) |
| What-if simulation | run_what_if_scenarios() — adversarial testing without live state changes |

---

## Key Concepts

### Federated Learning
A machine-learning approach where data is trained across multiple
organisations/nodes **without sharing any raw data**.  Each organisation:

1. Trains a model locally on their own data.
2. Sends only model updates (weights).
3. A central server combines updates into a global model.
4. The improved global model is sent back to participants.

### Blockchain
A distributed digital ledger that records transactions securely,
transparently, and immutably across multiple computers.  Records are grouped
into "blocks" that are cryptographically linked together (chain), making
stored data extremely hard to change.

### Digital Twin
A virtual replica of a real-world object, system, or process that updates in
real time using data from sensors or data streams.  Used here to model
cardholder spending behaviour for fraud simulation and testing.




---

## 🔐 Role-Based Access Control (RBAC)

This branch introduces **RBAC** for secure model updates in the blockchain simulation (Research Task 2).

### Features
- Only authorized **bank nodes** can submit model updates
- Only **validators/admins** can approve blocks
- Unauthorized attempts are automatically rejected

### Security Benefits
- Prevents malicious model injection
- Enforces trust in federated learning updates
- Simulates permissioned blockchain access control

### Demo Screenshots
The demo screenshots are in `/docs/rbac_demo/`:

| Scenario | Screenshot |
|----------|------------|
| Successful authorized submission | `success_submission.png` |
| Rejected unauthorized submission | `unauthorized_rejection.png` |
| Valid block validation | `valid_validation.png` |
| Failed validation (not enough validators) | `failed_validation.png` |

**Run the demo locally:**

```bash
python research_task_2/main.py
