"""
main.py  –  Research Task 2
-----------------------------
Blockchain Simulation for Federated Learning Model Updates
with Role-Based Access Control (RBAC) Demo

Usage:
    python research_task_2/main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_2.blockchain import (
    Blockchain,
    ModelUpdateRecord,
    Peer,
    hash_model_coef,
)

# ==============================
# RBAC (Role-Based Access Control)
# Added by: Daniel Waterman
# ==============================

class Role:
    ADMIN = "admin"
    BANK = "bank"
    VALIDATOR = "validator"
    OBSERVER = "observer"


class RBACPeer:
    """Separate peer class for RBAC demo"""
    def __init__(self, peer_id, role):
        self.peer_id = peer_id
        self.role = role


def can_submit_model(peer: RBACPeer) -> bool:
    return peer.role == Role.BANK


def can_validate(peer: RBACPeer) -> bool:
    return peer.role in [Role.ADMIN, Role.VALIDATOR]


def submit_model_update(peer: RBACPeer, update: str):
    if not can_submit_model(peer):
        raise PermissionError(f"Peer {peer.peer_id} is not authorized to submit updates")
    print(f" Model update by {peer.peer_id} accepted: {update}")


def validate_block(peers: list[RBACPeer]):
    validators = [p for p in peers if can_validate(p)]
    if len(validators) < 2:
        raise Exception(" Not enough authorized validators to approve block")
    print(f" Block validated by {len(validators)} authorized validators")


# -----------------------------
# Existing blockchain simulation
# -----------------------------

def print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Set up the peer network (simulates Hyperledger Fabric peers)
    # ------------------------------------------------------------------
    print_section("Step 1 – Initialise Peer Network (Hyperledger Fabric simulation)")

    peers = [
        Peer("Peer-BankA"),
        Peer("Peer-BankB"),
        Peer("Peer-BankC"),
        Peer("Peer-Regulator"),
    ]
    print(f"  Network peers : {[p.peer_id for p in peers]}")
    print(f"  Min endorsements required : 2")

    blockchain = Blockchain(peers=peers, min_endorsements=2)
    print("  Genesis block created.")

    # ------------------------------------------------------------------
    # 2. Simulate three banks submitting model updates (one per bank)
    # ------------------------------------------------------------------
    print_section("Step 2 – Simulate ML Model Update Submissions")

    # Dummy coefficient arrays (from Research Task 1)
    dummy_updates = [
        {
            "bank_id": "Bank A",
            "coef": [[0.12, -0.45, 0.78, 0.33, -0.21, 0.56, 0.09, -0.67,
                       0.34, 0.11, -0.88, 0.44, 0.20, -0.15, 0.63, 0.07,
                       -0.29, 0.51, 0.18, -0.74, 0.39, 0.06, -0.53, 0.27,
                       0.42, -0.10, 0.68, 0.14, 0.05]],
            "metrics": {"accuracy": 0.9985, "f1_score": 0.8421, "recall": 0.8000},
        },
        {
            "bank_id": "Bank B",
            "coef": [[0.15, -0.41, 0.80, 0.30, -0.19, 0.53, 0.11, -0.64,
                       0.36, 0.13, -0.85, 0.47, 0.22, -0.12, 0.60, 0.09,
                       -0.31, 0.54, 0.20, -0.71, 0.37, 0.08, -0.50, 0.25,
                       0.44, -0.08, 0.65, 0.16, 0.07]],
            "metrics": {"accuracy": 0.9982, "f1_score": 0.8103, "recall": 0.7755},
        },
        {
            "bank_id": "Bank C",
            "coef": [[0.10, -0.48, 0.76, 0.35, -0.23, 0.58, 0.07, -0.70,
                       0.32, 0.09, -0.91, 0.41, 0.18, -0.17, 0.65, 0.05,
                       -0.27, 0.49, 0.16, -0.77, 0.41, 0.04, -0.56, 0.29,
                       0.40, -0.12, 0.71, 0.12, 0.03]],
            "metrics": {"accuracy": 0.9979, "f1_score": 0.7893, "recall": 0.7551},
        },
    ]

    for round_num, upd in enumerate(dummy_updates, start=1):
        coef_hash = hash_model_coef(upd["coef"])
        record = ModelUpdateRecord(
            bank_id=upd["bank_id"],
            round_number=round_num,
            coef_hash=coef_hash,
            metrics=upd["metrics"],
        )
        block = blockchain.add_record(record)
        print(
            f"  ✓ Block #{block.index} added for {upd['bank_id']}  "
            f"(hash: {block.hash[:20]}…)"
        )

    # ------------------------------------------------------------------
    # 3. Print the full ledger
    # ------------------------------------------------------------------
    print_section("Step 3 – Full Blockchain Ledger")
    blockchain.print_chain()

    # ------------------------------------------------------------------
    # 4. Validate chain integrity (expect: valid)
    # ------------------------------------------------------------------
    print_section("Step 4 – Chain Integrity Validation (before tampering)")
    valid, message = blockchain.is_valid()
    status = "✓ PASS" if valid else "✗ FAIL"
    print(f"  {status}  –  {message}")

    # ------------------------------------------------------------------
    # 5. Tamper with a block and re-validate (expect: invalid)
    # ------------------------------------------------------------------
    print_section("Step 5 – Tamper Detection Demonstration")
    print("  Tampering with Block #2 data (simulating model poisoning attack)…")
    blockchain.tamper_block(
        index=2,
        new_data={
            "bank_id": "Bank B",
            "round_number": 2,
            "coef_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "metrics": {"accuracy": 0.9999, "f1_score": 0.9999, "recall": 0.9999},
            "timestamp": blockchain.chain[2].data.get("timestamp", 0),
        },
    )

    valid, message = blockchain.is_valid()
    status = "✓ PASS" if valid else "✗ FAIL (tampering detected – chain is invalid)"
    print(f"  {status}")
    print(f"  Detail: {message}")

    print("\n  ✓ Research Task 2 complete.\n")


if __name__ == "__main__":
    main()


# ==============================
# RBAC Demo
# ==============================
print("\n" + "="*60)
print("RBAC Demo – Authorized vs Unauthorized Model Updates")
print("="*60)

bank_peer = RBACPeer("BankA", Role.BANK)
bad_peer = RBACPeer("HackerNode", Role.OBSERVER)
validator1 = RBACPeer("Validator1", Role.VALIDATOR)
validator2 = RBACPeer("Admin1", Role.ADMIN)

# Valid submission
submit_model_update(bank_peer, "model_weights_v1")

# Invalid submission → should raise PermissionError
try:
    submit_model_update(bad_peer, "malicious_weights")
except PermissionError as e:
    print(f" Access denied: {e}")

# Valid block validation
validate_block([bank_peer, validator1, validator2])

# Invalid block validation → not enough validators
try:
    validate_block([bank_peer, bad_peer])
except Exception as e:
    print(f" Validation failed: {e}")