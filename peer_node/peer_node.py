#!/usr/bin/env python3
"""
peer_node.py — Federated Learning Blockchain Peer Node
=======================================================
A lightweight HTTP server that simulates one Hyperledger Fabric peer.

Each running instance IS one peer.  Run multiple containers (or processes
on different ports) to build a real distributed endorsement network.

Environment variables
---------------------
PEER_ID   : Unique name for this peer (default: "peer-<hostname>")
PORT      : Port to listen on (default: 5000)
KNOWN_PEERS: Comma-separated peer base URLs to advertise for discovery

API endpoints
-------------
GET  /health              → {"status": "ok", "peer_id": "..."}
GET  /info                → peer metadata (id, joined, chain length)
GET  /peers               → known peer URLs for discovery
POST /endorse             → sign a block candidate; returns endorsement sig
POST /chain/append        → append a pre-endorsed block to this peer's chain
GET  /chain               → full chain as JSON
GET  /chain/latest        → last block only
POST /chain/validate      → validate this peer's chain; returns result
POST /chain/sync          → replace local chain with a provided one (if longer & valid)
"""

import hashlib
import json
import logging
import os
import socket
import time
from datetime import datetime, timezone
from threading import Lock

from flask import Flask, jsonify, request

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PEER_ID = os.environ.get("PEER_ID", f"peer-{socket.gethostname()}")
PORT    = int(os.environ.get("PORT", 5000))
KNOWN_PEERS = [
    p.strip().rstrip("/")
    for p in os.environ.get("KNOWN_PEERS", "").split(",")
    if p.strip()
]

logging.basicConfig(
    level=logging.INFO,
    format=f"[%(asctime)s] [{PEER_ID}] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Blockchain data structures (no sklearn required here)
# ---------------------------------------------------------------------------

GENESIS_HASH = "0" * 64
GENESIS_TIMESTAMP = 1700000000.0
GENESIS_DATA = {"message": "Genesis Block — Federated Learning Ledger"}
_chain_lock  = Lock()


def _sha256(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True).encode()
    ).hexdigest()


def _make_block(
    index: int,
    data,
    previous_hash: str,
    endorsements: list,
    timestamp: float | None = None,
) -> dict:
    block = {
        "index":         index,
        "timestamp":     time.time() if timestamp is None else float(timestamp),
        "data":          data,
        "previous_hash": previous_hash,
        "endorsements":  endorsements,
    }
    block["hash"] = _sha256(block)
    return block


def _validate_chain(chain: list) -> tuple[bool, str]:
    for i in range(1, len(chain)):
        cur, prev = chain[i], chain[i - 1]
        # Recompute hash (without the stored hash field)
        check = {k: v for k, v in cur.items() if k != "hash"}
        if cur["hash"] != _sha256(check):
            return False, f"Block {i}: hash mismatch."
        if cur["previous_hash"] != prev["hash"]:
            return False, f"Block {i}: broken link to block {i - 1}."
    return True, "Chain is valid."


# ---------------------------------------------------------------------------
# Node state
# ---------------------------------------------------------------------------

_genesis = _make_block(
    index=0,
    data=GENESIS_DATA,
    previous_hash=GENESIS_HASH,
    endorsements=[],
    timestamp=GENESIS_TIMESTAMP,
)
_chain: list[dict] = [_genesis]
_joined_at = datetime.now(timezone.utc).isoformat()

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "peer_id": PEER_ID})


@app.get("/info")
def info():
    with _chain_lock:
        length = len(_chain)
        last   = _chain[-1]["hash"]
    return jsonify({
        "peer_id":      PEER_ID,
        "joined_at":    _joined_at,
        "chain_length": length,
        "last_hash":    last,
        "known_peers":  len(KNOWN_PEERS),
    })


@app.get("/peers")
def peers():
    return jsonify({"peer_id": PEER_ID, "peers": KNOWN_PEERS})


@app.post("/endorse")
def endorse():
    """
    Body: { "block_hash": "<hex>" }
    Returns: { "peer_id": "...", "endorsement": "<sha256 hex>" }

    The endorsement is SHA-256( peer_id + block_hash ) — the same
    algorithm used by the Peer class in app.py.
    """
    body = request.get_json(silent=True) or {}
    block_hash = body.get("block_hash", "")
    if not block_hash:
        return jsonify({"error": "block_hash is required"}), 400

    sig = hashlib.sha256((PEER_ID + block_hash).encode()).hexdigest()
    log.info("Endorsed block %s…", block_hash[:16])
    return jsonify({"peer_id": PEER_ID, "endorsement": sig})


@app.post("/chain/append")
def chain_append():
    """
    Body: a fully-formed block dict (index, timestamp, data,
          previous_hash, endorsements, hash).
    Appends it to this peer's chain after basic validation.
    """
    block = request.get_json(silent=True)
    if not block:
        return jsonify({"error": "block JSON required"}), 400

    with _chain_lock:
        expected_index = len(_chain)
        if block.get("index") != expected_index:
            return jsonify({
                "error": f"Expected block index {expected_index}, got {block.get('index')}"
            }), 409

        if block.get("previous_hash") != _chain[-1]["hash"]:
            return jsonify({"error": "previous_hash does not match last block"}), 409

        # Verify stored hash
        check = {k: v for k, v in block.items() if k != "hash"}
        if block.get("hash") != _sha256(check):
            return jsonify({"error": "Block hash is invalid"}), 400

        _chain.append(block)
        log.info("Appended block #%d  hash=%s…", block["index"], block["hash"][:16])

    return jsonify({"status": "appended", "index": block["index"], "hash": block["hash"]}), 201


@app.get("/chain")
def get_chain():
    with _chain_lock:
        snapshot = list(_chain)
    return jsonify({"peer_id": PEER_ID, "length": len(snapshot), "chain": snapshot})


@app.get("/chain/latest")
def chain_latest():
    with _chain_lock:
        last = _chain[-1]
    return jsonify(last)


@app.post("/chain/validate")
def chain_validate():
    with _chain_lock:
        snapshot = list(_chain)
    valid, msg = _validate_chain(snapshot)
    return jsonify({
        "peer_id": PEER_ID,
        "valid":   valid,
        "message": msg,
        "length":  len(snapshot),
    })


@app.post("/chain/sync")
def chain_sync():
    """
    Body: { "chain": [ <block>, ... ] }
    Replaces this peer's chain if the incoming chain is longer and valid.
    """
    body = request.get_json(silent=True) or {}
    incoming = body.get("chain", [])

    if not isinstance(incoming, list) or len(incoming) == 0:
        return jsonify({"error": "chain array required"}), 400

    valid, msg = _validate_chain(incoming)
    if not valid:
        return jsonify({"replaced": False, "reason": f"Invalid chain: {msg}"}), 400

    with _chain_lock:
        local_len = len(_chain)
        incoming_len = len(incoming)
        same_length_but_different_tip = (
            incoming_len == local_len and incoming[-1].get("hash") != _chain[-1].get("hash")
        )

        if incoming_len > local_len or same_length_but_different_tip:
            _chain.clear()
            _chain.extend(incoming)
            log.info("Chain replaced via sync. New length: %d", len(_chain))
            return jsonify({"replaced": True, "length": len(_chain)})
        return jsonify({"replaced": False, "reason": "Incoming chain is not newer."})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    log.info("Starting peer node '%s' on port %d", PEER_ID, PORT)
    app.run(host="0.0.0.0", port=PORT, debug=False)
