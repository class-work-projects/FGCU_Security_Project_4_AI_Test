#!/usr/bin/env python3
"""
app.py — FGCU Federated Learning Fraud Detection System
========================================================
A single interactive application combining all three research tasks:

  • Federated Learning  (Research Task 1)
  • Blockchain Trust Layer  (Research Task 2)
  • Digital Twin Layer  (Research Task 3)

Usage:
    python app.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any
import pickle
import threading

# Optional Flask API for runtime model management (runs in background thread)
try:
    from flask import Flask, jsonify, request
    _HAS_FLASK = True
except Exception:
    _HAS_FLASK = False

# ── Third-party ───────────────────────────────────────────────────────────────
try:
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    sys.exit(f"[ERROR] Missing dependency: {exc}\nRun: pip install -r requirements.txt")


# ===========================================================================
# 1. DATA LOADER
# ===========================================================================

_CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "creditcard.csv")
_REMOTE_PEERS_PATH = os.path.join(os.path.dirname(__file__), "remote_peers.json")
_SEED = 42


def _load_dataset() -> "pd.DataFrame":
    if os.path.exists(_CSV_PATH):
        print(f"  [data] Loading real dataset from {_CSV_PATH} …")
        return pd.read_csv(_CSV_PATH)
    print("  [data] creditcard.csv not found — generating 10 000-row synthetic dataset.")
    return _generate_synthetic()


def _generate_synthetic(n_samples: int = 10_000, fraud_rate: float = 0.0017) -> "pd.DataFrame":
    rng = np.random.default_rng(_SEED)
    n_fraud = max(1, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    def _block(n: int, label: int) -> "np.ndarray":
        pca = rng.normal(loc=(0.0 if label == 0 else 1.5), scale=1.5, size=(n, 28))
        t   = rng.uniform(0, 172_800, (n, 1))
        amt = rng.exponential(scale=(88 if label == 0 else 320), size=(n, 1))
        cls = np.full((n, 1), label)
        return np.hstack([t, pca, amt, cls])

    data = np.vstack([_block(n_legit, 0), _block(n_fraud, 1)])
    rng.shuffle(data)
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = pd.DataFrame(data, columns=cols)
    df["Class"] = df["Class"].astype(int)
    return df


def _normalize_peer_url(url: str) -> str:
    return url.strip().rstrip("/")


def _load_startup_remote_urls() -> list[str]:
    if not os.path.exists(_REMOTE_PEERS_PATH):
        return []
    try:
        with open(_REMOTE_PEERS_PATH, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        print(f"  [Peers] Could not read remote peers config: {exc}")
        return []

    if isinstance(payload, list):
        urls = payload
    elif isinstance(payload, dict):
        urls = payload.get("startup_nodes", [])
    else:
        urls = []

    normalized: list[str] = []
    for item in urls:
        if isinstance(item, str) and item.strip():
            normalized.append(_normalize_peer_url(item))
    return normalized


# ===========================================================================
# 2. FEDERATED LEARNING
# ===========================================================================

_FEATURE_COLS: list[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def _partition(df: "pd.DataFrame", n: int = 3) -> "list[pd.DataFrame]":
    """Split *df* into *n* equal partitions after a reproducible shuffle."""
    shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    chunk = len(shuffled) // n
    return [
        shuffled.iloc[i * chunk : (i + 1) * chunk if i < n - 1 else len(shuffled)]
        for i in range(n)
    ]


class BankModel:
    """Local logistic-regression fraud-detection model for one bank."""

    def __init__(self, bank_id: str) -> None:
        self.bank_id = bank_id
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42, solver="lbfgs"
        )
        self.coef_: "np.ndarray | None" = None
        self.intercept_: "np.ndarray | None" = None
        self._scaler_fitted = False

    def train(self, df: "pd.DataFrame") -> None:
        X = self.scaler.fit_transform(df[_FEATURE_COLS].values)
        y = df["Class"].values
        self.model.fit(X, y)
        self.coef_ = self.model.coef_.copy()
        self.intercept_ = self.model.intercept_.copy()
        self._scaler_fitted = True

    def predict(self, df: "pd.DataFrame") -> "np.ndarray":
        X = self.scaler.transform(df[_FEATURE_COLS].values)
        return self.model.predict(X)

    def evaluate(self, df: "pd.DataFrame") -> "dict[str, float]":
        y_true = df["Class"].values
        y_pred = self.predict(df)
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "recall":   round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        }

    def get_update(self) -> dict:
        if self.coef_ is None:
            raise RuntimeError(f"{self.bank_id} has not been trained yet.")
        return {
            "bank_id":   self.bank_id,
            "coef":      self.coef_.tolist(),
            "intercept": self.intercept_.tolist(),
        }

    def apply_weights(self, coef: list, intercept: list) -> None:
        """Overwrite this model's weights with externally provided arrays."""
        self.model.coef_ = np.array(coef)
        self.model.intercept_ = np.array(intercept)
        self.model.classes_ = np.array([0, 1])
        self.coef_ = self.model.coef_.copy()
        self.intercept_ = self.model.intercept_.copy()


class FederatedServer:
    """Central aggregation server implementing FedAvg."""

    def __init__(self) -> None:
        self.global_coef_: "np.ndarray | None" = None
        self.global_intercept_: "np.ndarray | None" = None
        self.round = 0

    def aggregate(self, updates: list[dict]) -> None:
        self.global_coef_ = np.array([u["coef"] for u in updates]).mean(axis=0)
        self.global_intercept_ = np.array([u["intercept"] for u in updates]).mean(axis=0)
        self.round += 1

    def get_global(self) -> "tuple[np.ndarray, np.ndarray]":
        if self.global_coef_ is None:
            raise RuntimeError("No aggregation round has been completed.")
        return self.global_coef_, self.global_intercept_


# ===========================================================================
# 3. BLOCKCHAIN
# ===========================================================================

def _sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Block:
    """Single immutable, hash-linked block."""

    def __init__(
        self,
        index: int,
        data: Any,
        previous_hash: str,
        endorsements: "list[str] | None" = None,
        timestamp: "float | None" = None,
    ) -> None:
        self.index = index
        self.timestamp = time.time() if timestamp is None else float(timestamp)
        self.data = data
        self.previous_hash = previous_hash
        self.endorsements: list[str] = endorsements or []
        self.hash = self._compute_hash()

    def _compute_hash(self) -> str:
        payload = {
            "index": self.index,
            "timestamp": self.timestamp,
            "data": self.data,
            "previous_hash": self.previous_hash,
            "endorsements": self.endorsements,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "index":         self.index,
            "timestamp":     self.timestamp,
            "data":          self.data,
            "previous_hash": self.previous_hash,
            "endorsements":  self.endorsements,
            "hash":          self.hash,
        }


class Peer:
    """Local in-process simulated peer."""

    def __init__(self, peer_id: str) -> None:
        self.peer_id = peer_id
        self.url: str = ""          # empty = local
        self.enabled = True

    def endorse(self, block: Block) -> "str | None":
        return hashlib.sha256((self.peer_id + block.hash).encode()).hexdigest()

    def push_block(self, block: Block) -> bool:
        """No-op for local peers (chain is shared in-process)."""
        return True

    def is_enabled(self) -> bool:
        return self.enabled

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def is_remote(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"Peer(local, id={self.peer_id})"


class RemotePeer:
    """HTTP peer node running in a Docker container (or anywhere reachable)."""

    _TIMEOUT = 5  # seconds

    def __init__(self, url: str) -> None:
        # Normalise — strip trailing slash
        self.url = url.rstrip("/")
        self.peer_id = self._fetch_peer_id()
        self.enabled = True

    # ------------------------------------------------------------------
    def _http(self, method: str, path: str, body: "dict | None" = None) -> dict:
        full_url = self.url + path
        data     = json.dumps(body).encode() if body is not None else None
        headers  = {"Content-Type": "application/json"}
        req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self._TIMEOUT) as resp:
            return json.loads(resp.read().decode())

    def _fetch_peer_id(self) -> str:
        try:
            info = self._http("GET", "/health")
            return info.get("peer_id", self.url)
        except Exception:
            # Fall back to URL as ID if the node is temporarily unreachable
            return self.url

    # ------------------------------------------------------------------
    def endorse(self, block: Block) -> "str | None":
        """Ask the remote node to sign the block hash. Returns None on failure."""
        try:
            resp = self._http("POST", "/endorse", {"block_hash": block.hash})
            return resp.get("endorsement")
        except Exception as exc:
            print(f"  [RemotePeer] {self.peer_id} endorsement failed: {exc}")
            return None

    def push_block(self, block: Block) -> bool:
        """Push the committed block to the remote node's chain."""
        try:
            self._http("POST", "/chain/append", block.to_dict())
            return True
        except Exception as exc:
            print(f"  [RemotePeer] {self.peer_id} push failed: {exc}")
            return False

    def sync_chain(self, chain: "list[Block]") -> dict:
        """Send our full chain to the remote peer (consensus sync)."""
        try:
            payload = {"chain": [b.to_dict() for b in chain]}
            return self._http("POST", "/chain/sync", payload)
        except Exception as exc:
            return {"replaced": False, "reason": str(exc)}

    def get_info(self) -> dict:
        try:
            return self._http("GET", "/info")
        except Exception as exc:
            return {"error": str(exc)}

    def get_known_peers(self) -> dict:
        try:
            return self._http("GET", "/peers")
        except Exception as exc:
            return {"error": str(exc), "peers": []}

    def validate_remote_chain(self) -> dict:
        try:
            return self._http("POST", "/chain/validate", {})
        except Exception as exc:
            return {"error": str(exc)}

    def is_remote(self) -> bool:
        return True

    def is_enabled(self) -> bool:
        return self.enabled

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def __repr__(self) -> str:
        return f"RemotePeer(id={self.peer_id}, url={self.url})"


class Blockchain:
    """Permissioned, SHA-256 hash-linked chain with endorsement policy."""

    GENESIS_HASH = "0" * 64
    GENESIS_TIMESTAMP = 1700000000.0
    GENESIS_DATA = {"message": "Genesis Block — Federated Learning Ledger"}
    LEDGER_PATH = os.path.join(os.path.dirname(__file__), "data", "app_blockchain_ledger.json")

    def __init__(self, peers: list[Peer], min_endorsements: int = 2) -> None:
        self.peers = peers
        self.min_endorsements = min_endorsements
        self.chain: list[Block] = self._load_chain_from_disk()

    def _create_genesis_block(self) -> Block:
        return Block(
            0,
            self.GENESIS_DATA,
            self.GENESIS_HASH,
            timestamp=self.GENESIS_TIMESTAMP,
        )

    def _load_chain_from_disk(self) -> list[Block]:
        genesis = self._create_genesis_block()
        if not os.path.exists(self.LEDGER_PATH):
            return [genesis]

        try:
            with open(self.LEDGER_PATH, "r", encoding="utf-8") as fh:
                payload = json.load(fh)

            blocks_raw = payload.get("chain", payload)
            if not isinstance(blocks_raw, list) or not blocks_raw:
                return [genesis]

            loaded: list[Block] = []
            for raw in blocks_raw:
                b = Block(
                    index=raw["index"],
                    data=raw["data"],
                    previous_hash=raw["previous_hash"],
                    endorsements=raw.get("endorsements", []),
                    timestamp=raw["timestamp"],
                )
                if raw.get("hash") != b.hash:
                    raise ValueError(f"Stored hash mismatch for block {b.index}")
                loaded.append(b)

            first = loaded[0]
            if (
                first.index != 0
                or first.previous_hash != self.GENESIS_HASH
                or first.hash != genesis.hash
            ):
                raise ValueError("Genesis block does not match expected value")

            for i in range(1, len(loaded)):
                if loaded[i].previous_hash != loaded[i - 1].hash:
                    raise ValueError(f"Broken chain link at block {i}")

            return loaded
        except Exception as exc:
            print(f"  [Blockchain] Ledger load failed ({exc}); starting from genesis.")
            return [genesis]

    def _persist_chain(self) -> None:
        os.makedirs(os.path.dirname(self.LEDGER_PATH), exist_ok=True)
        payload = {
            "saved_at": time.time(),
            "chain": [b.to_dict() for b in self.chain],
        }
        with open(self.LEDGER_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    @property
    def last_block(self) -> Block:
        return self.chain[-1]

    def _active_peers(self) -> list:
        return [p for p in self.peers if p.is_enabled()]

    def add_record(self, data: dict) -> Block:
        candidate = Block(len(self.chain), data, self.last_block.hash)

        active_peers = self._active_peers()
        if len(active_peers) < self.min_endorsements:
            raise ValueError(
                f"Block rejected: only {len(active_peers)} active peer(s), "
                f"need {self.min_endorsements}."
            )

        # Collect endorsements — remote peers may return None on failure
        endorsements = []
        for p in active_peers:
            sig = p.endorse(candidate)
            if sig is not None:
                endorsements.append(sig)

        if len(endorsements) < self.min_endorsements:
            raise ValueError(
                f"Block rejected: only {len(endorsements)}/{self.min_endorsements} "
                f"endorsement(s) succeeded."
            )
        candidate.endorsements = endorsements
        candidate.hash = candidate._compute_hash()
        self.chain.append(candidate)
        self._persist_chain()

        # Push committed block to all remote peers
        for p in active_peers:
            if p.is_remote():
                if not p.push_block(candidate):
                    # Recover from missed blocks or hash drift by forcing full-chain sync.
                    result = p.sync_chain(self.chain)
                    status = "replaced" if result.get("replaced") else result.get("reason", "sync skipped")
                    print(f"  [RemotePeer] {p.peer_id} recovery sync: {status}")

        return candidate

    def is_valid(self) -> "tuple[bool, str]":
        for i in range(1, len(self.chain)):
            cur, prev = self.chain[i], self.chain[i - 1]
            if cur.hash != cur._compute_hash():
                return False, f"Block {i}: hash mismatch — data may have been tampered."
            if cur.previous_hash != prev.hash:
                return False, f"Block {i}: broken chain link to block {i - 1}."
        return True, "All blocks verified — chain is intact."


# ===========================================================================
# 4. DIGITAL TWIN
# ===========================================================================

_APPROVE_THR = 0.40
_BLOCK_THR   = 0.75
_W_AMT, _W_GEO, _W_TIME = 0.40, 0.40, 0.20
_SIG_K, _SIG_MID = 0.80, 3.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-_SIG_K * (x - _SIG_MID)))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6_371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def _decision(risk: float) -> str:
    if risk < _APPROVE_THR:  return "Approved"
    if risk < _BLOCK_THR:    return "Flagged"
    return "Blocked"


class CardholderTwin:
    """Virtual replica of a single cardholder's spending behaviour."""

    def __init__(
        self,
        cid: str,
        avg_amount: float,
        std_amount: float,
        home_lat: float,
        home_lon: float,
        radius_km: float,
        hours: "list[int] | None" = None,
    ) -> None:
        self.cardholder_id = cid
        self.avg_amount = avg_amount
        self.std_amount = max(float(std_amount), 1.0)
        self.home_lat   = home_lat
        self.home_lon   = home_lon
        self.radius_km  = max(float(radius_km), 1.0)
        self.hours      = set(hours) if hours is not None else set(range(8, 22))

    def score(self, amount: float, lat: float, lon: float, hour: int) -> float:
        z       = abs(amount - self.avg_amount) / self.std_amount
        a_risk  = _sigmoid(z)
        dist    = _haversine_km(self.home_lat, self.home_lon, lat, lon)
        g_risk  = _sigmoid(dist / self.radius_km)
        t_risk  = 0.0 if hour in self.hours else 0.5
        raw     = _W_AMT * a_risk + _W_GEO * g_risk + _W_TIME * t_risk
        return round(min(1.0, max(0.0, raw)), 4)


# ===========================================================================
# 5. APPLICATION STATE
# ===========================================================================

class _AppState:
    def __init__(self) -> None:
        self.df: "pd.DataFrame | None" = None
        self.banks = [BankModel("Bank A"), BankModel("Bank B"), BankModel("Bank C")]
        self.server = FederatedServer()
        self.trained = False

        self.blockchain = Blockchain(
            peers=[
                Peer("peer0-BankA"),
                Peer("peer1-BankB"),
                Peer("peer2-BankC"),
                Peer("peer3-Regulator"),
            ],
            min_endorsements=2,
        )
        self._load_startup_remote_peers()

        # Model versioning: directory to store saved model files and active model name
        self.models_dir = os.path.join(os.path.dirname(__file__), "models")
        if os.path.exists(self.models_dir) and not os.path.isdir(self.models_dir):
            # Handle accidental existing file named 'models'
            backup_path = self.models_dir + ".bak"
            print(f"  [models] warning: '{self.models_dir}' exists as file; moving to '{backup_path}'")
            os.replace(self.models_dir, backup_path)
        os.makedirs(self.models_dir, exist_ok=True)
        self.active_model_name: "str | None" = None

        # Default cardholder digital twins
        self.twins: dict[str, CardholderTwin] = {
            "CH-001": CardholderTwin(
                "CH-001", avg_amount=85.0, std_amount=40.0,
                home_lat=26.53, home_lon=-81.87,   # Fort Myers, FL
                radius_km=50.0,
            ),
            "CH-002": CardholderTwin(
                "CH-002", avg_amount=200.0, std_amount=80.0,
                home_lat=25.77, home_lon=-80.19,   # Miami, FL
                radius_km=30.0,
            ),
            "CH-003": CardholderTwin(
                "CH-003", avg_amount=50.0, std_amount=20.0,
                home_lat=28.54, home_lon=-81.38,   # Orlando, FL
                radius_km=40.0,
            ),
        }

    def ensure_data(self) -> None:
        if self.df is None:
            self.df = _load_dataset()

    def require_trained(self) -> bool:
        if not self.trained:
            print("\n  [!] No trained model available.  Run option 1 (Re-train) first.")
            return False
        return True

    def _load_startup_remote_peers(self) -> None:
        urls = _load_startup_remote_urls()
        if not urls:
            return

        print(f"  [Peers] Loading {len(urls)} startup remote peer(s) from {_REMOTE_PEERS_PATH} …")
        connected = 0
        for url in urls:
            try:
                ok, msg = _connect_remote_peer(self, url, discover=True, verbose=False)
                if ok:
                    connected += 1
                else:
                    print(f"  [Peers] {msg}")
            except Exception as exc:
                print(f"  [Peers] Could not connect to {url}: {exc}")
        print(f"  [Peers] Startup connection complete: {connected} connected.")


# -- Model versioning helpers -------------------------------------------------
def _list_models_in_dir(models_dir: str) -> list[str]:
    try:
        return sorted([f for f in os.listdir(models_dir) if f.endswith(".pkl")])
    except Exception:
        return []


def _load_model_file(path: str):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _apply_model_to_runtime(state: _AppState, model_obj, model_name: str) -> None:
    # Expect a BankModel instance — apply its scaler and weights to Bank A slot
    if not isinstance(model_obj, BankModel):
        raise TypeError("Model file does not contain a BankModel instance.")
    state.banks[0].scaler = model_obj.scaler
    state.banks[0].model = model_obj.model
    state.banks[0].coef_ = model_obj.coef_
    state.banks[0].intercept_ = model_obj.intercept_
    state.banks[0]._scaler_fitted = True
    state.trained = True
    state.active_model_name = model_name


# Global pointer set in main() so Flask routes can access runtime state
_APP_STATE_GLOBAL: "_AppState | None" = None


if _HAS_FLASK:
    flask_app = Flask(__name__)

    @flask_app.route("/models", methods=["GET"])
    def api_list_models():
        state = _APP_STATE_GLOBAL
        if state is None:
            return jsonify({"error": "app state not initialized"}), 500
        files = _list_models_in_dir(state.models_dir)
        return jsonify({"models": files, "active": state.active_model_name})

    @flask_app.route("/models/switch", methods=["POST"])
    def api_switch_model():
        state = _APP_STATE_GLOBAL
        if state is None:
            return jsonify({"error": "app state not initialized"}), 500
        try:
            payload = request.get_json(force=True)
        except Exception:
            return jsonify({"error": "invalid JSON payload"}), 400
        if not payload or "model" not in payload:
            return jsonify({"error": "missing 'model' field"}), 400
        name = str(payload["model"]).strip()
        if not name:
            return jsonify({"error": "empty model name"}), 400
        model_path = os.path.join(state.models_dir, name)
        if not os.path.exists(model_path):
            return jsonify({"error": "model not found"}), 404
        try:
            obj = _load_model_file(model_path)
            _apply_model_to_runtime(state, obj, name)
            return jsonify({"ok": True, "active": name})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    def require_trained(self) -> bool:
        if not self.trained:
            print("\n  [!] No trained model available.  Run option 1 (Re-train) first.")
            return False
        return True

    def _load_startup_remote_peers(self) -> None:
        urls = _load_startup_remote_urls()
        if not urls:
            return

        print(f"  [Peers] Loading {len(urls)} startup remote peer(s) from {_REMOTE_PEERS_PATH} …")
        connected = 0
        for url in urls:
            try:
                ok, msg = _connect_remote_peer(self, url, discover=True, verbose=False)
                if ok:
                    connected += 1
                else:
                    print(f"  [Peers] {msg}")
            except Exception as exc:
                print(f"  [Peers] Could not connect to {url}: {exc}")
        print(f"  [Peers] Startup connection complete: {connected} connected.")


# ===========================================================================
# 6. MENU ACTIONS
# ===========================================================================

_SEP = "=" * 62
_DIV = "─" * 62


def _pause() -> None:
    input("\n  Press Enter to return to the menu…")


def _pick_twin(state: _AppState) -> "CardholderTwin | None":
    print("\n  Registered cardholders:")
    for cid, t in state.twins.items():
        print(f"    {cid}  (avg ${t.avg_amount:.0f}, home {t.home_lat:.2f}°N {abs(t.home_lon):.2f}°W)")
    cid = input("\n  Cardholder ID [Enter = CH-001]: ").strip() or "CH-001"
    if cid not in state.twins:
        print(f"  [!] Unknown cardholder '{cid}'.  Defaulting to CH-001.")
        cid = "CH-001"
    return state.twins[cid]


# ─── Option 1 — Re-train ──────────────────────────────────────────────────────

def _retrain(state: _AppState) -> None:
    print(f"\n{_SEP}\n  RE-TRAIN — Federated Learning\n{_SEP}")
    state.ensure_data()
    round_num = state.server.round + 1
    print(f"  Starting training round #{round_num} …\n")

    partitions = _partition(state.df)

    for bank, partition in zip(state.banks, partitions):
        bank.__init__(bank.bank_id)          # reset model & scaler
        bank.train(partition)
        m = bank.evaluate(partition)
        print(f"  {bank.bank_id}:")
        print(f"    Accuracy : {m['accuracy']}")
        print(f"    F1 Score : {m['f1_score']}")
        print(f"    Recall   : {m['recall']}")

    updates = [b.get_update() for b in state.banks]
    state.server.aggregate(updates)
    state.trained = True

    # Evaluate global model using Bank A's scaler on the full dataset
    try:
        g_coef, g_int = state.server.get_global()
        proxy = BankModel("Global")
        proxy.scaler = state.banks[0].scaler
        proxy.apply_weights(g_coef.tolist(), g_int.tolist())
        gm = proxy.evaluate(state.df)
        print(f"\n  Global Model (FedAvg — round #{state.server.round}):")
        print(f"    Accuracy : {gm['accuracy']}")
        print(f"    F1 Score : {gm['f1_score']}")
        print(f"    Recall   : {gm['recall']}")
        # Save global model artifact to models directory for versioning
        try:
            fname = f"global_round{state.server.round}_{int(time.time())}.pkl"
            path = os.path.join(state.models_dir, fname)
            with open(path, "wb") as fh:
                pickle.dump(proxy, fh)
            print(f"\n  ✓ Saved global model to models/{fname}")
        except Exception:
            print("\n  [!] Could not save global model artifact.")
    except Exception as exc:
        print(f"\n  Global model evaluation error: {exc}")

    print(f"\n  Training round #{state.server.round} complete.")
    _pause()


# ─── Option 2 — Test a transaction ───────────────────────────────────────────

def _test_transaction(state: _AppState) -> None:
    print(f"\n{_SEP}\n  TEST A TRANSACTION\n{_SEP}")
    print("  This combines Digital Twin risk scoring with the ML fraud model.\n")

    twin = _pick_twin(state)

    try:
        amount = float(input("  Transaction amount ($): ").strip())
        lat    = float(input("  Latitude  (e.g. 26.53): ").strip())
        lon    = float(input("  Longitude (e.g. -81.87): ").strip())
        hour   = int(input("  Hour of day (0–23): ").strip())
    except ValueError:
        print("  [!] Invalid input.")
        _pause()
        return

    # Digital twin risk score
    risk     = twin.score(amount, lat, lon, hour)
    decision = _decision(risk)

    print(f"\n  {_DIV}")
    print(f"  Cardholder  : {twin.cardholder_id}")
    print(f"  Amount      : ${amount:.2f}")
    print(f"  Location    : {lat:.4f}, {lon:.4f}")
    print(f"  Hour        : {hour:02d}:00")
    print(f"  {_DIV}")
    print(f"  Risk Score  : {risk:.4f}")
    print(f"  Decision    : {decision}")

    # ML model prediction (requires prior training)
    if state.trained and state.banks[0]._scaler_fitted:
        print(f"\n  ML Model Prediction (Bank A logistic regression):")
        row = {f"V{i}": 0.0 for i in range(1, 29)}
        row["Amount"] = amount
        # Build a minimal feature row; PCA features default to 0 (population mean)
        test_df = pd.DataFrame([row])
        try:
            pred  = state.banks[0].predict(test_df)[0]
            label = "FRAUD" if pred == 1 else "Legitimate"
            print(f"  Prediction  : {label}")
        except Exception as exc:
            print(f"  (ML prediction unavailable: {exc})")
    elif state.trained:
        print("\n  [i] ML model loaded but scaler not yet fitted — re-train to enable predictions.")
    else:
        print("\n  [i] Train the model (option 1) to also get an ML prediction.")

    _pause()


# ─── Option 3 — Upload model to blockchain ───────────────────────────────────

def _upload_to_blockchain(state: _AppState) -> None:
    print(f"\n{_SEP}\n  UPLOAD MODEL UPDATES TO BLOCKCHAIN\n{_SEP}")

    if not state.require_trained():
        _pause()
        return

    state.ensure_data()
    sample = state.df.sample(min(1000, len(state.df)), random_state=42)
    round_num = state.server.round
    print(f"  Uploading round #{round_num} updates from {len(state.banks)} banks …\n")

    for bank in state.banks:
        update   = bank.get_update()
        coef_hash = _sha256(update["coef"])
        metrics  = bank.evaluate(sample)
        record = {
            "bank_id":      bank.bank_id,
            "round_number": round_num,
            "coef":         update["coef"],
            "intercept":    update["intercept"],
            "coef_hash":    coef_hash,
            "metrics":      metrics,
            "timestamp":    time.time(),
            "is_global":    False,
        }
        block = state.blockchain.add_record(record)
        print(f"  ✓ {bank.bank_id} → Block #{block.index}  ({block.hash[:24]}…)")

    # Also post the aggregated global model
    g_coef, g_int = state.server.get_global()
    proxy = BankModel("Global")
    proxy.scaler = state.banks[0].scaler
    proxy.apply_weights(g_coef.tolist(), g_int.tolist())
    global_metrics = proxy.evaluate(sample)
    global_record = {
        "bank_id":      "Global (FedAvg)",
        "round_number": round_num,
        "coef":         g_coef.tolist(),
        "intercept":    g_int.tolist(),
        "coef_hash":    _sha256(g_coef.tolist()),
        "metrics":      global_metrics,
        "timestamp":    time.time(),
        "is_global":    True,
    }
    block = state.blockchain.add_record(global_record)
    print(f"  ✓ Global Model → Block #{block.index}  ({block.hash[:24]}…)")
    print(f"\n  Chain now has {len(state.blockchain.chain)} block(s) (including genesis).")
    _pause()


# ─── Option 4 — Download latest model ────────────────────────────────────────

def _download_latest(state: _AppState) -> None:
    print(f"\n{_SEP}\n  DOWNLOAD LATEST MODEL FROM BLOCKCHAIN\n{_SEP}")

    # Prefer the latest global-model block; fall back to any non-genesis block
    target: "Block | None" = None
    for block in reversed(state.blockchain.chain):
        if block.index == 0:
            continue
        if isinstance(block.data, dict) and block.data.get("is_global"):
            target = block
            break

    if target is None:
        for block in reversed(state.blockchain.chain):
            if block.index > 0:
                target = block
                break

    if target is None:
        print("  [!] No model records on the blockchain.  Upload first (option 3).")
        _pause()
        return

    d = target.data
    print(f"  Found Block #{target.index}")
    print(f"  Source    : {d.get('bank_id', 'N/A')}")
    print(f"  Round     : {d.get('round_number', 'N/A')}")
    print(f"  Timestamp : {datetime.fromtimestamp(target.timestamp).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Coef hash : {d.get('coef_hash', 'N/A')}")

    coef      = d.get("coef")
    intercept = d.get("intercept")

    if not coef or not intercept:
        print("\n  [!] Block does not contain coefficient data.")
        _pause()
        return

    # Verify integrity
    recomputed = _sha256(coef)
    if recomputed == d.get("coef_hash"):
        print("\n  ✓ Coefficient integrity verified (hash matches blockchain record).")
    else:
        print("\n  ✗ WARNING: Coefficient hash mismatch — stored data may be corrupted!")

    # Apply weights to all bank models and the server
    for bank in state.banks:
        bank.apply_weights(coef, intercept)
    state.server.global_coef_ = np.array(coef)
    state.server.global_intercept_ = np.array(intercept)
    state.trained = True

    print("  ✓ Weights applied to all local models.")
    print("  [i] Run option 1 (Re-train) to fit scalers for live ML predictions.")

    # Save the downloaded model to models/ for versioning and later switching
    try:
        proxy_saved = BankModel("DownloadedFromChain")
        proxy_saved.scaler = state.banks[0].scaler
        proxy_saved.apply_weights(coef, intercept)
        fname = f"download_block{target.index}_{int(time.time())}.pkl"
        path = os.path.join(state.models_dir, fname)
        with open(path, "wb") as fh:
            pickle.dump(proxy_saved, fh)
        print(f"  ✓ Saved downloaded model to models/{fname}")
    except Exception:
        print("  [!] Could not save downloaded model artifact.")

    metrics = d.get("metrics", {})
    if metrics:
        print(f"\n  Reported Metrics (from blockchain):")
        print(f"    Accuracy : {metrics.get('accuracy', 'N/A')}")
        print(f"    F1 Score : {metrics.get('f1_score', 'N/A')}")
        print(f"    Recall   : {metrics.get('recall', 'N/A')}")

    _pause()


# ─── Option 5 — Verify blockchain ────────────────────────────────────────────

def _verify_blockchain(state: _AppState) -> None:
    print(f"\n{_SEP}\n  VERIFY BLOCKCHAIN INTEGRITY\n{_SEP}")

    valid, msg = state.blockchain.is_valid()
    status = "✓ VALID" if valid else "✗ INVALID"

    print(f"\n  Status  : {status}")
    print(f"  Detail  : {msg}")
    print(f"  Blocks  : {len(state.blockchain.chain)}  (1 genesis + {len(state.blockchain.chain)-1} model record(s))")
    print(f"  Peers   : {len(state.blockchain.peers)}")
    print(f"  Min endorsements required: {state.blockchain.min_endorsements}")
    _pause()


# ─── Option 6 — View ledger ───────────────────────────────────────────────────

def _view_ledger(state: _AppState) -> None:
    print(f"\n{_SEP}\n  BLOCKCHAIN LEDGER\n{_SEP}")

    for block in state.blockchain.chain:
        ts = datetime.fromtimestamp(block.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n  Block #{block.index}  [{ts}]")
        print(f"    Hash      : {block.hash}")
        print(f"    Prev Hash : {block.previous_hash}")
        if block.index == 0:
            print(f"    Data      : {block.data.get('message', '')}")
        else:
            d = block.data
            print(f"    Bank/Src  : {d.get('bank_id', 'N/A')}")
            print(f"    Round     : {d.get('round_number', 'N/A')}")
            ch = d.get("coef_hash", "N/A")
            print(f"    Coef Hash : {ch[:40]}{'…' if len(ch) > 40 else ''}")
            m = d.get("metrics", {})
            if m:
                print(
                    f"    Metrics   : "
                    f"Acc={m.get('accuracy','?')}  "
                    f"F1={m.get('f1_score','?')}  "
                    f"Recall={m.get('recall','?')}"
                )
            print(f"    Endorsed  : {len(block.endorsements)} peer(s)")
        print(f"  {_DIV}")

    _pause()


# ─── Option 7 — What-if scenarios ────────────────────────────────────────────

def _what_if(state: _AppState) -> None:
    print(f"\n{_SEP}\n  WHAT-IF ADVERSARIAL SCENARIOS\n{_SEP}")
    print("  Test adversarial conditions against a cardholder twin")
    print("  without altering any live state.\n")
    print("  1. Pre-defined scenarios  (card cloning, overseas, high-value, off-hours)")
    print("  2. Custom scenario")
    mode = input("\n  Choice [1/2]: ").strip()

    twin = _pick_twin(state)

    if mode == "2":
        print("\n  Enter scenario details:")
        try:
            desc   = input("  Description: ").strip() or "Custom scenario"
            amount = float(input("  Amount ($): ").strip())
            lat    = float(input("  Latitude: ").strip())
            lon    = float(input("  Longitude: ").strip())
            hour   = int(input("  Hour (0–23): ").strip())
        except ValueError:
            print("  [!] Invalid input.")
            _pause()
            return
        scenarios = [{"description": desc, "amount": amount, "lat": lat, "lon": lon, "hour": hour}]
    else:
        avg = twin.avg_amount
        scenarios = [
            {"description": "Normal local purchase",
             "amount": avg,       "lat": twin.home_lat, "lon": twin.home_lon, "hour": 14},
            {"description": "Card cloning — overseas (London, UK)",
             "amount": avg,       "lat": 51.51,         "lon": -0.13,         "hour": 14},
            {"description": "Sudden high-value purchase (10× avg)",
             "amount": avg * 10,  "lat": twin.home_lat, "lon": twin.home_lon, "hour": 14},
            {"description": "Off-hours transaction (3 AM)",
             "amount": avg,       "lat": twin.home_lat, "lon": twin.home_lon, "hour": 3},
            {"description": "Combined: overseas + high-value + off-hours (Tokyo)",
             "amount": avg * 8,   "lat": 35.68,         "lon": 139.69,        "hour": 2},
        ]

    print(f"\n  Scenarios for {twin.cardholder_id}:")
    fmt = "  {:<44} {:>6}  {}"
    print(fmt.format("Description", " Risk", "Decision"))
    print("  " + _DIV)
    for s in scenarios:
        risk = twin.score(s["amount"], s["lat"], s["lon"], s["hour"])
        print(fmt.format(s["description"][:44], f"{risk:.4f}", _decision(risk)))

    _pause()


# ─── Option 8 — Show model metrics ───────────────────────────────────────────

def _show_metrics(state: _AppState) -> None:
    print(f"\n{_SEP}\n  CURRENT MODEL METRICS\n{_SEP}")

    if not state.require_trained():
        _pause()
        return

    state.ensure_data()
    n = min(2000, len(state.df))
    sample = state.df.sample(n, random_state=99)
    print(f"  Evaluated on {n} randomly sampled rows.\n")

    for bank in state.banks:
        try:
            m = bank.evaluate(sample)
            print(f"  {bank.bank_id}:")
            print(f"    Accuracy : {m['accuracy']}")
            print(f"    F1 Score : {m['f1_score']}")
            print(f"    Recall   : {m['recall']}")
        except Exception as exc:
            print(f"  {bank.bank_id}: error — {exc}")

    try:
        g_coef, g_int = state.server.get_global()
        proxy = BankModel("Global")
        proxy.scaler = state.banks[0].scaler
        proxy.apply_weights(g_coef.tolist(), g_int.tolist())
        gm = proxy.evaluate(sample)
        print(f"\n  Global Model (FedAvg — round #{state.server.round}):")
        print(f"    Accuracy : {gm['accuracy']}")
        print(f"    F1 Score : {gm['f1_score']}")
        print(f"    Recall   : {gm['recall']}")
    except Exception as exc:
        print(f"\n  Global model error: {exc}")

    _pause()


# ─── Option P — Manage peers ────────────────────────────────────────────────

def _extract_host_port(url: str) -> "tuple[str, int | None]":
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    return host, parsed.port


def _resolve_docker_ip_for_port(host_port: int | None) -> str:
    if host_port is None:
        return "unknown"
    try:
        ps = subprocess.run(
            ["docker", "ps", "--filter", f"publish={host_port}", "--format", "{{.ID}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        container_id = ps.stdout.strip().splitlines()[0] if ps.stdout.strip() else ""
        if not container_id:
            return "unknown"

        inspect = subprocess.run(
            [
                "docker",
                "inspect",
                "-f",
                "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                container_id,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        ip = inspect.stdout.strip()
        return ip or "unknown"
    except Exception:
        return "unknown"


def _peer_ip_label(peer: Any) -> str:
    if not peer.is_remote():
        return "local"

    host, port = _extract_host_port(peer.url)
    if host in {"localhost", "127.0.0.1"}:
        return _resolve_docker_ip_for_port(port)
    return host or "unknown"


def _remote_url_exists(peers: list[Any], url: str) -> bool:
    return any(p.is_remote() and getattr(p, "url", "") == url for p in peers)


def _discover_peers_from_seed(state: "_AppState", seed: RemotePeer) -> int:
    discovered = 0
    payload = seed.get_known_peers()
    for raw_url in payload.get("peers", []):
        if not isinstance(raw_url, str):
            continue
        next_url = _normalize_peer_url(raw_url)
        if not next_url or _remote_url_exists(state.blockchain.peers, next_url):
            continue
        try:
            rp = RemotePeer(next_url)
            state.blockchain.peers.append(rp)
            discovered += 1
        except Exception:
            continue
    return discovered


def _connect_remote_peer(
    state: "_AppState",
    url: str,
    discover: bool = True,
    verbose: bool = True,
) -> tuple[bool, str]:
    normalized = _normalize_peer_url(url)
    if not normalized:
        return False, "URL cannot be empty"

    if _remote_url_exists(state.blockchain.peers, normalized):
        return False, f"Remote peer '{normalized}' is already connected"

    rp = RemotePeer(normalized)
    state.blockchain.peers.append(rp)

    # Immediately push our current chain to the new remote peer.
    sync = rp.sync_chain(state.blockchain.chain)
    if verbose:
        if sync.get("replaced"):
            print("    Chain synced to remote node.")
        else:
            print(f"    Sync note: {sync.get('reason', 'ok')}")

    discovered = _discover_peers_from_seed(state, rp) if discover else 0
    suffix = f"; discovered {discovered} additional peer(s)" if discovered else ""
    return True, f"Remote peer '{rp.peer_id}' connected ({normalized}){suffix}."


def _manage_peers(state: _AppState) -> None:
    while True:
        print(f"\n{_SEP}\n  BLOCKCHAIN PEER NETWORK\n{_SEP}")

        local_peers  = [p for p in state.blockchain.peers if not p.is_remote()]
        remote_peers = [p for p in state.blockchain.peers if p.is_remote()]
        active_peers = [p for p in state.blockchain.peers if p.is_enabled()]

        print(f"\n  Total peers: {len(state.blockchain.peers)}  "
              f"(active {len(active_peers)}, min {state.blockchain.min_endorsements} endorsement(s) required)\n")

        print(f"  LOCAL (simulated, in-process)  — {len(local_peers)} peer(s)")
        print("    #   Name                         IP      Status")
        for i, p in enumerate(state.blockchain.peers):
            if not p.is_remote():
                status = "ENABLED" if p.is_enabled() else "DISABLED"
                print(f"    [{i}] {p.peer_id:<28} {_peer_ip_label(p):<7} {status}")

        print(f"\n  REMOTE (Docker / network nodes) — {len(remote_peers)} peer(s)")
        if remote_peers:
            print("    #   Name                         IP               Status")
            for i, p in enumerate(state.blockchain.peers):
                if p.is_remote():
                    if not p.is_enabled():
                        status = "DISABLED"
                    else:
                        info = p.get_info()
                        chain_len = info.get("chain_length", "?")
                        err       = info.get("error", "")
                        status    = f"chain={chain_len}" if not err else f"UNREACHABLE ({err})"
                    ip_label = _peer_ip_label(p)
                    print(f"    [{i}] {p.peer_id:<28} {ip_label:<16} {status}")
        else:
            print("    (none — run 'docker compose up --build' to start remote peers)")

        print("""
  WHAT ARE PEERS?
  ─────────────────────────────────────────────────────────────
  Local peers   — simulated nodes inside this Python process.
                  Useful for demos when no Docker is available.
  Remote peers  — real HTTP nodes running in Docker containers.
                  Each container is a separate process with its
                  own chain copy.  Connect them here so that every
                  committed block is pushed to all containers and
                  endorsements are fetched over the network.

  To start remote peers:
    docker compose up --build          (from this project folder)
  Default addresses: localhost:6000 … localhost:6003
""")
        print("  A  — Add local peer (simulated)")
        print("  D  — Connect a remote Docker peer (by URL)")
        print("  T  — Toggle peer enabled/disabled (temporary)")
        print("  R  — Remove a peer by index")
        print("  M  — Change minimum endorsements required")
        print("  S  — Sync local chain → all remote peers")
        print("  V  — Validate chain on all remote peers")
        print("  L  — Refresh peer list/status")
        print("  Enter — Back to main menu")

        sub = input("\n  Choice: ").strip().upper()

        if sub == "":
            break

        elif sub == "A":
            pid = input("  New local peer ID (e.g. peer4-AuditFirm): ").strip()
            if not pid:
                print("  [!] Peer ID cannot be empty.")
            elif any(p.peer_id == pid for p in state.blockchain.peers):
                print(f"  [!] A peer named '{pid}' already exists.")
            else:
                state.blockchain.peers.append(Peer(pid))
                print(f"  ✓ Local peer '{pid}' added.")

        elif sub == "D":
            print("  Example URL: http://localhost:6004")
            print("  (docker compose peers are at localhost:6000–6003)")
            url = input("  Peer URL: ").strip()
            if not url:
                print("  [!] URL cannot be empty.")
            else:
                print(f"  Connecting to {url} …")
                try:
                    ok, msg = _connect_remote_peer(state, url, discover=True, verbose=True)
                    if ok:
                        print(f"  ✓ {msg}")
                    else:
                        print(f"  [!] {msg}")
                except Exception as exc:
                    print(f"  [!] Could not connect: {exc}")

        elif sub == "R":
            if len(state.blockchain.peers) <= 1:
                print("  [!] Cannot remove the last peer.")
            else:
                try:
                    idx = int(input("  Index to remove: ").strip())
                    removed = state.blockchain.peers.pop(idx)
                    active_after = len([p for p in state.blockchain.peers if p.is_enabled()])
                    state.blockchain.min_endorsements = min(
                        state.blockchain.min_endorsements,
                        max(1, active_after),
                    )
                    print(f"  ✓ Peer '{removed.peer_id}' removed.")
                except (ValueError, IndexError):
                    print("  [!] Invalid index.")

        elif sub == "T":
            try:
                idx = int(input("  Index to toggle: ").strip())
                peer = state.blockchain.peers[idx]
                peer.set_enabled(not peer.is_enabled())
                mode = "ENABLED" if peer.is_enabled() else "DISABLED"
                print(f"  ✓ Peer '{peer.peer_id}' is now {mode}.")

                active_after = len([p for p in state.blockchain.peers if p.is_enabled()])
                if state.blockchain.min_endorsements > active_after:
                    state.blockchain.min_endorsements = max(1, active_after)
                    print(
                        "  [i] Minimum endorsements adjusted to "
                        f"{state.blockchain.min_endorsements} to match active peers."
                    )
            except (ValueError, IndexError):
                print("  [!] Invalid index.")

        elif sub == "M":
            try:
                n = int(input(
                    f"  New minimum endorsements [current={state.blockchain.min_endorsements}]: "
                ).strip())
                active_count = len([p for p in state.blockchain.peers if p.is_enabled()])
                if n < 1:
                    print("  [!] Minimum must be at least 1.")
                elif n > active_count:
                    print(f"  [!] Cannot require {n} endorsements "
                          f"with only {active_count} active peer(s).")
                else:
                    state.blockchain.min_endorsements = n
                    print(f"  ✓ Minimum endorsements set to {n}.")
            except ValueError:
                print("  [!] Invalid number.")

        elif sub == "S":
            remote = [p for p in state.blockchain.peers if p.is_remote() and p.is_enabled()]
            if not remote:
                print("  [!] No enabled remote peers connected.")
            else:
                print(f"  Syncing chain ({len(state.blockchain.chain)} blocks) "
                      f"to {len(remote)} remote peer(s) …")
                for p in remote:
                    result = p.sync_chain(state.blockchain.chain)
                    status = "replaced" if result.get("replaced") else result.get("reason", "ok")
                    print(f"    {p.peer_id}: {status}")

        elif sub == "V":
            remote = [p for p in state.blockchain.peers if p.is_remote() and p.is_enabled()]
            if not remote:
                print("  [!] No enabled remote peers connected.")
            else:
                print(f"  Requesting chain validation from {len(remote)} remote peer(s) …\n")
                for p in remote:
                    result = p.validate_remote_chain()
                    if "error" in result:
                        print(f"    {p.peer_id}: UNREACHABLE — {result['error']}")
                    else:
                        icon = "✓" if result.get("valid") else "✗"
                        print(f"    {icon} {p.peer_id}: {result.get('message', '?')}  "
                              f"(chain length={result.get('length', '?')})")

        elif sub == "L":
            continue
        else:
            print("  [!] Unknown option.")


# ─── Option 9 — Manage cardholder twins ──────────────────────────────────────

def _manage_twins(state: _AppState) -> None:
    print(f"\n{_SEP}\n  MANAGE CARDHOLDER TWINS\n{_SEP}")
    print("  1. List all twins")
    print("  2. Add a new twin")
    print("  3. Remove a twin")
    sub = input("\n  Choice [1/2/3]: ").strip()

    if sub == "1":
        print()
        for cid, t in state.twins.items():
            hrs = sorted(t.hours)
            hr_str = f"{hrs[0]:02d}:00–{hrs[-1]:02d}:59" if hrs else "all hours"
            print(f"  {cid}")
            print(f"    Avg amount : ${t.avg_amount:.2f}  (±${t.std_amount:.2f})")
            print(f"    Home       : {t.home_lat:.4f}°N, {t.home_lon:.4f}°W")
            print(f"    Radius     : {t.radius_km:.0f} km")
            print(f"    Active hrs : {hr_str}")

    elif sub == "2":
        print("\n  Enter details for the new twin:")
        try:
            cid    = input("  Cardholder ID: ").strip()
            if not cid:
                print("  [!] ID cannot be empty.")
                _pause()
                return
            avg    = float(input("  Average transaction amount ($): ").strip())
            std    = float(input("  Std deviation of amounts ($): ").strip())
            lat    = float(input("  Home latitude: ").strip())
            lon    = float(input("  Home longitude: ").strip())
            radius = float(input("  Typical activity radius (km): ").strip())
            hrs_in = input("  Active hours range (e.g. 8-21) [Enter = 8-21]: ").strip()
            if hrs_in:
                lo, hi = (int(x) for x in hrs_in.split("-"))
                hours: "list[int] | None" = list(range(lo, hi + 1))
            else:
                hours = None
            state.twins[cid] = CardholderTwin(cid, avg, std, lat, lon, radius, hours)
            print(f"\n  ✓ Twin '{cid}' registered.")
        except Exception as exc:
            print(f"  [!] Failed to create twin: {exc}")

    elif sub == "3":
        cid = input("  Cardholder ID to remove: ").strip()
        if cid in state.twins:
            del state.twins[cid]
            print(f"  ✓ Twin '{cid}' removed.")
        else:
            print(f"  [!] No twin found for '{cid}'.")

    _pause()


# ===========================================================================
# 7. MAIN LOOP
# ===========================================================================

_MENU = """\

  1. Re-train AI model          (Federated Learning)
  2. Test a transaction         (Digital Twin + ML)
  3. Upload model to blockchain
  4. Download latest model from blockchain
  5. Verify blockchain integrity
  6. View full blockchain ledger
  7. Run what-if adversarial scenarios
  8. Show current model metrics
  9. Manage cardholder twins  P. Manage blockchain peers  0. Exit
"""

_ACTIONS = {
    "1": _retrain,
    "2": _test_transaction,
    "3": _upload_to_blockchain,
    "4": _download_latest,
    "5": _verify_blockchain,
    "6": _view_ledger,
    "7": _what_if,
    "8": _show_metrics,
    "9": _manage_twins,
    "p": _manage_peers,
    "P": _manage_peers,
}


def main() -> None:
    state = _AppState()
    # Expose state to Flask endpoints (if enabled) and start API thread
    global _APP_STATE_GLOBAL
    _APP_STATE_GLOBAL = state
    if _HAS_FLASK:
        port = int(os.environ.get("PORT", 5000))
        def _run_flask():
            try:
                flask_app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
            except Exception as exc:
                print(f"  [Flask] server failed: {exc}")

        t = threading.Thread(target=_run_flask, daemon=True)
        t.start()
        print(f"  [API] Flask model-management API running on http://127.0.0.1:{port}")

    while True:
        trained_str = (
            f"Yes (round {state.server.round})" if state.trained else "No"
        )
        print(f"\n{_SEP}")
        print("  FGCU — Federated Learning Fraud Detection System")
        print(_SEP)
        print(_MENU)
        print(
            f"  Status: Trained={trained_str}"
            f"  |  Chain={len(state.blockchain.chain)} block(s)"
            f"  |  Twins={len(state.twins)}"
        )

        choice = input("\n  Enter option: ").strip()
        if choice == "0":
            print("\n  Goodbye.\n")
            break
        action = _ACTIONS.get(choice)
        if action:
            action(state)
        else:
            print("  [!] Invalid option — please enter a number from the menu.")


if __name__ == "__main__":
    main()
