"""
tests/test_research_task_2.py
Tests for the Research Task 2 blockchain module.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_2.blockchain import (
    Block,
    Blockchain,
    ModelUpdateRecord,
    Peer,
    hash_model_coef,
)


# ---------------------------------------------------------------------------
# hash_model_coef
# ---------------------------------------------------------------------------

class TestHashModelCoef:
    def test_deterministic(self):
        coef = [[0.1, 0.2, 0.3]]
        assert hash_model_coef(coef) == hash_model_coef(coef)

    def test_different_coef_different_hash(self):
        assert hash_model_coef([[0.1]]) != hash_model_coef([[0.2]])

    def test_returns_64_char_hex(self):
        h = hash_model_coef([[0.5, -0.3]])
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------

class TestBlock:
    def test_hash_changes_on_data_modification(self):
        block = Block(index=1, data={"key": "value"}, previous_hash="0" * 64)
        original_hash = block.hash
        block.data = {"key": "modified"}
        # _compute_hash should now differ from stored hash
        assert block._compute_hash() != original_hash

    def test_to_dict_keys(self):
        block = Block(index=0, data="genesis", previous_hash="0" * 64)
        d = block.to_dict()
        for key in ("index", "timestamp", "data", "previous_hash", "hash"):
            assert key in d


# ---------------------------------------------------------------------------
# Peer
# ---------------------------------------------------------------------------

class TestPeer:
    def test_endorse_returns_string(self):
        peer = Peer("TestPeer")
        block = Block(index=1, data={"msg": "test"}, previous_hash="0" * 64)
        sig = peer.endorse(block)
        assert isinstance(sig, str)
        assert len(sig) == 64

    def test_different_peers_different_endorsements(self):
        block = Block(index=1, data={"msg": "test"}, previous_hash="0" * 64)
        sig_a = Peer("PeerA").endorse(block)
        sig_b = Peer("PeerB").endorse(block)
        assert sig_a != sig_b


# ---------------------------------------------------------------------------
# Blockchain
# ---------------------------------------------------------------------------

class TestBlockchain:
    def _make_chain(self, min_endorsements=2):
        peers = [Peer(f"Peer{i}") for i in range(3)]
        return Blockchain(peers=peers, min_endorsements=min_endorsements)

    def _make_record(self, bank_id="Bank A", round_num=1):
        return ModelUpdateRecord(
            bank_id=bank_id,
            round_number=round_num,
            coef_hash=hash_model_coef([[0.1, 0.2]]),
            metrics={"accuracy": 0.99, "f1_score": 0.85, "recall": 0.80},
        )

    def test_genesis_block_exists(self):
        chain = self._make_chain()
        assert len(chain.chain) == 1
        assert chain.chain[0].index == 0

    def test_add_record_increases_chain_length(self):
        chain = self._make_chain()
        chain.add_record(self._make_record())
        assert len(chain.chain) == 2

    def test_added_block_has_endorsements(self):
        chain = self._make_chain()
        block = chain.add_record(self._make_record())
        assert len(block.endorsements) >= 2

    def test_valid_chain_passes(self):
        chain = self._make_chain()
        chain.add_record(self._make_record("Bank A", 1))
        chain.add_record(self._make_record("Bank B", 2))
        valid, msg = chain.is_valid()
        assert valid

    def test_tamper_detected(self):
        chain = self._make_chain()
        chain.add_record(self._make_record("Bank A", 1))
        chain.tamper_block(1, {"tampered": True})
        valid, msg = chain.is_valid()
        assert not valid
        assert "mismatch" in msg.lower() or "tamper" in msg.lower() or "hash" in msg.lower()

    def test_tamper_genesis_raises(self):
        chain = self._make_chain()
        with pytest.raises(IndexError):
            chain.tamper_block(0, {})

    def test_insufficient_endorsements_raises(self):
        peers = [Peer("OnlyPeer")]
        chain = Blockchain(peers=peers, min_endorsements=5)
        with pytest.raises(ValueError):
            chain.add_record(self._make_record())

    def test_hash_linking(self):
        chain = self._make_chain()
        chain.add_record(self._make_record("Bank A", 1))
        chain.add_record(self._make_record("Bank B", 2))
        assert chain.chain[2].previous_hash == chain.chain[1].hash
