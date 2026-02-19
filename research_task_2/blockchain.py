"""
blockchain.py
-------------
A simple proof-of-concept blockchain designed to store machine-learning
model update records, as described in the PowerPoint (Slide 10).

Key properties inspired by Hyperledger Fabric concepts:
  * Immutability  – each block contains the SHA-256 hash of the previous block.
  * Tamper detection – re-hashing reveals any modification to block data.
  * Endorsement simulation – a block must be "endorsed" (signed) by a
    configurable minimum number of peers before it is appended.
  * Transparency – every participant can validate the entire chain.

Usage:
    from research_task_2.blockchain import Blockchain, ModelUpdateRecord
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict, field
from typing import Any


# ---------------------------------------------------------------------------
# Model-update record  (the data stored in each block)
# ---------------------------------------------------------------------------

@dataclass
class ModelUpdateRecord:
    """Represents a single federated-learning model-update submission."""

    bank_id: str                     # e.g. "Bank A"
    round_number: int                # FL training round
    coef_hash: str                   # SHA-256 of serialised coefficients
    metrics: dict[str, float]        # accuracy, f1, recall reported by bank
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------

class Block:
    """A single immutable block in the chain."""

    def __init__(
        self,
        index: int,
        data: Any,
        previous_hash: str,
        endorsements: list[str] | None = None,
    ) -> None:
        self.index = index
        self.timestamp = time.time()
        self.data = data
        self.previous_hash = previous_hash
        self.endorsements: list[str] = endorsements or []
        self.hash = self._compute_hash()

    # ------------------------------------------------------------------
    def _compute_hash(self) -> str:
        """SHA-256 digest of the block's content (excluding self.hash)."""
        block_string = json.dumps(
            {
                "index":         self.index,
                "timestamp":     self.timestamp,
                "data":          self.data,
                "previous_hash": self.previous_hash,
                "endorsements":  self.endorsements,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(block_string).hexdigest()

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "index":         self.index,
            "timestamp":     self.timestamp,
            "data":          self.data,
            "previous_hash": self.previous_hash,
            "endorsements":  self.endorsements,
            "hash":          self.hash,
        }

    def __repr__(self) -> str:
        return (
            f"Block(index={self.index}, "
            f"hash={self.hash[:12]}…, "
            f"prev={self.previous_hash[:12]}…)"
        )


# ---------------------------------------------------------------------------
# Peer  (simulates a Hyperledger Fabric peer / endorsing node)
# ---------------------------------------------------------------------------

class Peer:
    """Simulates a blockchain network peer that endorses proposed blocks."""

    def __init__(self, peer_id: str) -> None:
        self.peer_id = peer_id

    def endorse(self, block: Block) -> str:
        """Return a deterministic 'signature' (SHA-256 of peer_id + block hash)."""
        payload = (self.peer_id + block.hash).encode()
        return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Blockchain
# ---------------------------------------------------------------------------

class Blockchain:
    """Permissioned blockchain that stores ML model-update records.

    Parameters
    ----------
    peers : list[Peer]
        The endorsing peers in the network.
    min_endorsements : int
        Minimum number of peer endorsements required to add a block.
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, peers: list[Peer], min_endorsements: int = 2) -> None:
        self.peers = peers
        self.min_endorsements = min_endorsements
        self.chain: list[Block] = [self._create_genesis_block()]

    # ------------------------------------------------------------------
    def _create_genesis_block(self) -> Block:
        genesis = Block(
            index=0,
            data={"message": "Genesis Block – Federated Learning Ledger"},
            previous_hash=self.GENESIS_HASH,
        )
        return genesis

    @property
    def last_block(self) -> Block:
        return self.chain[-1]

    # ------------------------------------------------------------------
    def add_record(self, record: ModelUpdateRecord) -> Block:
        """Validate endorsements, then append a new block to the chain.

        Raises
        ------
        ValueError
            If the record cannot gather enough peer endorsements.
        """
        candidate = Block(
            index=len(self.chain),
            data=record.to_dict(),
            previous_hash=self.last_block.hash,
        )

        # Collect endorsements from peers
        endorsements = [peer.endorse(candidate) for peer in self.peers]
        candidate.endorsements = endorsements

        if len(endorsements) < self.min_endorsements:
            raise ValueError(
                f"Block rejected: only {len(endorsements)} endorsement(s), "
                f"need {self.min_endorsements}."
            )

        # Re-hash now that endorsements are included
        candidate.hash = candidate._compute_hash()
        self.chain.append(candidate)
        return candidate

    # ------------------------------------------------------------------
    def is_valid(self) -> tuple[bool, str]:
        """Validate the integrity of the entire chain.

        Returns (True, "Chain is valid") or (False, <reason>).
        """
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]

            # Recompute hash and compare
            recomputed = current._compute_hash()
            if current.hash != recomputed:
                return False, (
                    f"Block {i} hash mismatch: "
                    f"stored={current.hash[:16]}… "
                    f"recomputed={recomputed[:16]}…"
                )

            # Check linkage
            if current.previous_hash != previous.hash:
                return False, (
                    f"Block {i} previous_hash does not match "
                    f"Block {i - 1} hash."
                )

        return True, "Chain is valid – no tampering detected."

    # ------------------------------------------------------------------
    def tamper_block(self, index: int, new_data: Any) -> None:
        """Deliberately corrupt a block's data (for tamper-detection demo)."""
        if index < 1 or index >= len(self.chain):
            raise IndexError(f"Block index {index} is out of range.")
        self.chain[index].data = new_data
        # NOTE: hash is intentionally NOT recomputed – simulates covert tampering

    # ------------------------------------------------------------------
    def print_chain(self) -> None:
        """Pretty-print every block."""
        print("\n" + "─" * 70)
        print("  BLOCKCHAIN LEDGER")
        print("─" * 70)
        for block in self.chain:
            print(f"  Block #{block.index}")
            print(f"    Timestamp    : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(block.timestamp))}")
            print(f"    Hash         : {block.hash}")
            print(f"    Prev Hash    : {block.previous_hash}")
            if block.index > 0:
                d = block.data
                print(f"    Bank         : {d.get('bank_id', 'N/A')}")
                print(f"    Round        : {d.get('round_number', 'N/A')}")
                print(f"    Coef Hash    : {d.get('coef_hash', 'N/A')[:20]}…")
                m = d.get("metrics", {})
                print(
                    f"    Metrics      : "
                    f"Accuracy={m.get('accuracy','?')}  "
                    f"F1={m.get('f1_score','?')}  "
                    f"Recall={m.get('recall','?')}"
                )
                print(f"    Endorsements : {len(block.endorsements)} peer(s)")
            print("─" * 70)


# ---------------------------------------------------------------------------
# Helper: hash model coefficients
# ---------------------------------------------------------------------------

def hash_model_coef(coef: list) -> str:
    """Return a SHA-256 hex digest of the serialised coefficient array."""
    serialised = json.dumps(coef, sort_keys=True).encode()
    return hashlib.sha256(serialised).hexdigest()
