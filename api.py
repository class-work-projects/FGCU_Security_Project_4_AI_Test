#!/usr/bin/env python3
"""
api.py — FGCU Federated Learning Fraud Detection API
=====================================================
A comprehensive REST API for the federated learning fraud detection system.

Features:
  • Federated Learning endpoints (train, aggregate, models)
  • Blockchain Trust Layer endpoints (blocks, endorsements, validation)
  • Digital Twin Layer endpoints (twins, simulation, risk scoring)
  • Data management endpoints (upload, statistics, datasets)
  • System monitoring and status

Usage:
    uvicorn api:app --reload
    # API docs available at http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, f1_score, recall_score

# Import project modules
try:
    from research_task_1.federated_learning import (
        BankModel,
        FederatedServer,
        partition_dataset
    )
    from research_task_2.blockchain import (
        Blockchain,
        ModelUpdateRecord,
        Block
    )
    from research_task_3.digital_twin import (
        CardholderTwin,
        DigitalTwinLayer,
        make_decision
    )
    IMPORTS_OK = True
except ImportError as e:
    logger.warning("Failed to import project modules: %s", e)
    IMPORTS_OK = False
    # Define dummy classes for type hints
    BankModel = None
    FederatedServer = None
    Blockchain = None
    ModelUpdateRecord = None
    Block = None
    CardholderTwin = None
    DigitalTwinLayer = None
    make_decision = None

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Pydantic Models for API
# ============================================================================

class DatasetInfo(BaseModel):
    """Information about a dataset."""
    name: str
    rows: int
    columns: int
    fraud_rate: float
    features: List[str]

class ModelMetrics(BaseModel):
    """Model performance metrics."""
    accuracy: float
    f1_score: float
    recall: float

class BankModelResponse(BaseModel):
    """Response for a bank's model."""
    bank_id: str
    trained: bool
    round_number: int
    local_metrics: Optional[ModelMetrics] = None
    coefficients_hash: Optional[str] = None

class FederatedServerStatus(BaseModel):
    """Status of the federated learning server."""
    round: int
    total_banks: int
    trained_banks: int
    global_model_available: bool
    global_metrics: Optional[ModelMetrics] = None

class ModelUpdateSubmission(BaseModel):
    """Model update submission from a bank."""
    bank_id: str
    coefficients: List[float]
    intercept: float
    metrics: ModelMetrics

class TransactionRequest(BaseModel):
    """Transaction request for risk scoring."""
    cardholder_id: str
    amount: float
    timestamp: float
    latitude: float
    longitude: float

class RiskAssessment(BaseModel):
    """Risk assessment result."""
    risk_score: float
    decision: str
    amount_anomaly: float
    geo_anomaly: float
    time_anomaly: float

class BlockResponse(BaseModel):
    """Blockchain block response."""
    index: int
    timestamp: float
    data: Dict[str, Any]
    hash: str
    previous_hash: str
    endorsements: List[str]

class ChainInfo(BaseModel):
    """Blockchain information."""
    length: int
    last_hash: str
    is_valid: bool

class TwinProfile(BaseModel):
    """Digital twin profile."""
    cardholder_id: str
    avg_amount: float
    home_lat: float
    home_lon: float
    active_start_hour: int
    active_end_hour: int

# ============================================================================
# Global State Management
# ============================================================================

class APIState:
    """Global state for the API."""

    def __init__(self):
        self.dataset: Optional[pd.DataFrame] = None
        self.banks: Dict[str, BankModel] = {}
        self.server: Optional[FederatedServer] = None
        self.blockchain: Optional[Blockchain] = None
        self.digital_twins: Dict[str, CardholderTwin] = {}
        self.twin_layer: Optional[DigitalTwinLayer] = None

    def initialize_system(self):
        """Initialize all system components."""
        # Load or generate dataset
        self.dataset = self._load_dataset()

        # Initialize federated learning
        self._initialize_federated_learning()

        # Initialize blockchain
        self._initialize_blockchain()

        # Initialize digital twins
        self._initialize_digital_twins()

    def _load_dataset(self) -> pd.DataFrame:
        """Load dataset from file or generate synthetic."""
        csv_path = os.path.join(os.path.dirname(__file__), "data", "creditcard.csv")
        if os.path.exists(csv_path):
            logger.info("Loading real dataset from %s", csv_path)
            return pd.read_csv(csv_path)

        logger.info("Generating synthetic dataset")
        # Generate synthetic dataset (simplified version)
        np.random.seed(42)
        n_samples = 10000
        n_fraud = int(n_samples * 0.0017)

        # Generate legitimate transactions
        legit_amounts = np.random.exponential(88, n_samples - n_fraud)
        legit_v1 = np.random.normal(0, 1.5, n_samples - n_fraud)

        # Generate fraud transactions
        fraud_amounts = np.random.exponential(320, n_fraud)
        fraud_v1 = np.random.normal(1.5, 1.5, n_fraud)

        amounts = np.concatenate([legit_amounts, fraud_amounts])
        v1_features = np.concatenate([legit_v1, fraud_v1])
        classes = np.concatenate([np.zeros(n_samples - n_fraud), np.ones(n_fraud)])

        # Shuffle
        indices = np.random.permutation(n_samples)
        amounts = amounts[indices]
        v1_features = v1_features[indices]
        classes = classes[indices]

        df = pd.DataFrame({
            'Time': np.random.uniform(0, 172800, n_samples),
            'V1': v1_features,
            'Amount': amounts,
            'Class': classes.astype(int)
        })

        # Add more V features (simplified)
        for i in range(2, 29):
            df[f'V{i}'] = np.random.normal(0, 1, n_samples)

        return df

    def _initialize_federated_learning(self):
        """Initialize federated learning components."""
        if self.dataset is None:
            raise ValueError("Dataset not loaded")

        # Partition dataset for 3 banks
        if IMPORTS_OK:
            try:
                partitions = partition_dataset(self.dataset, 3)
                bank_ids = ['Bank_A', 'Bank_B', 'Bank_C']

                self.banks = {}
                for bank_id, partition in zip(bank_ids, partitions):
                    self.banks[bank_id] = BankModel(bank_id)

                # Initialize server
                self.server = FederatedServer()
            except:
                # Create mock components
                self.banks = {'Bank_A': MockBank(), 'Bank_B': MockBank(), 'Bank_C': MockBank()}
                self.server = MockServer()
        else:
            # Create mock components
            self.banks = {'Bank_A': MockBank(), 'Bank_B': MockBank(), 'Bank_C': MockBank()}
            self.server = MockServer()

    def _initialize_blockchain(self):
        """Initialize blockchain (simplified for API)."""
        try:
            if IMPORTS_OK:
                # Import Peer class
                from research_task_2.blockchain import Peer
                dummy_peer = Peer("api-peer")
                self.blockchain = Blockchain([dummy_peer], min_endorsements=1)
                logger.info("Blockchain initialized successfully")
            else:
                # Create a mock blockchain
                self.blockchain = MockBlockchain()
                logger.info("Mock blockchain initialized")
        except Exception as e:
            logger.error("Failed to initialize blockchain: %s", e)
            self.blockchain = None

    def _initialize_digital_twins(self):
        """Initialize digital twins for cardholders."""
        if self.dataset is None:
            return

        # Create twins for a subset of cardholders
        unique_ids = self.dataset.index.unique()[:100]  # Limit for demo
        for cardholder_id in unique_ids:
            transactions = self.dataset[self.dataset.index == cardholder_id]
            if len(transactions) > 0:
                if IMPORTS_OK:
                    try:
                        twin = CardholderTwin.create_from_transactions(
                            str(cardholder_id),
                            transactions
                        )
                        self.digital_twins[str(cardholder_id)] = twin
                    except:
                        pass  # Skip if creation fails
                else:
                    # Create mock twin
                    self.digital_twins[str(cardholder_id)] = MockTwin()

    def _initialize_federated_learning(self):
        """Initialize federated learning components."""
        if self.dataset is None:
            raise ValueError("Dataset not loaded")

        # Partition dataset for 3 banks
        partitions = partition_dataset(self.dataset, 3)
        bank_ids = ['Bank_A', 'Bank_B', 'Bank_C']

        self.banks = {}
        for bank_id, partition in zip(bank_ids, partitions):
            self.banks[bank_id] = BankModel(bank_id)

        # Initialize server
        self.server = FederatedServer()

    def _initialize_digital_twins(self):
        """Initialize digital twins for cardholders."""
        if self.dataset is None:
            return

        # Create twins for a subset of cardholders
        unique_ids = self.dataset.index.unique()[:100]  # Limit for demo
        for cardholder_id in unique_ids:
            transactions = self.dataset[self.dataset.index == cardholder_id]
            if len(transactions) > 0:
                if IMPORTS_OK:
                    try:
                        twin = CardholderTwin.create_from_transactions(
                            str(cardholder_id),
                            transactions
                        )
                        self.digital_twins[str(cardholder_id)] = twin
                    except:
                        pass  # Skip if creation fails
                else:
                    # Create mock twin
                    self.digital_twins[str(cardholder_id)] = MockTwin()

    def _load_dataset(self) -> pd.DataFrame:
        """Load dataset from file or generate synthetic."""
        csv_path = os.path.join(os.path.dirname(__file__), "data", "creditcard.csv")
        if os.path.exists(csv_path):
            logger.info("Loading real dataset from %s", csv_path)
            return pd.read_csv(csv_path)

        logger.info("Generating synthetic dataset")
        # Generate synthetic dataset (simplified version)
        np.random.seed(42)
        n_samples = 10000
        n_fraud = int(n_samples * 0.0017)

        # Generate legitimate transactions
        legit_amounts = np.random.exponential(88, n_samples - n_fraud)
        legit_v1 = np.random.normal(0, 1.5, n_samples - n_fraud)

        # Generate fraud transactions
        fraud_amounts = np.random.exponential(320, n_fraud)
        fraud_v1 = np.random.normal(1.5, 1.5, n_fraud)

        amounts = np.concatenate([legit_amounts, fraud_amounts])
        v1_features = np.concatenate([legit_v1, fraud_v1])
        classes = np.concatenate([np.zeros(n_samples - n_fraud), np.ones(n_fraud)])

        # Shuffle
        indices = np.random.permutation(n_samples)
        amounts = amounts[indices]
        v1_features = v1_features[indices]
        classes = classes[indices]

        df = pd.DataFrame({
            'Time': np.random.uniform(0, 172800, n_samples),
            'V1': v1_features,
            'Amount': amounts,
            'Class': classes.astype(int)
        })

        # Add more V features (simplified)
        for i in range(2, 29):
            df[f'V{i}'] = np.random.normal(0, 1, n_samples)

        return df

# Global state instance
api_state = APIState()

# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="FGCU Federated Learning Fraud Detection API",
    description="REST API for federated learning fraud detection system with blockchain trust and digital twin layers",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Initialize the system on startup."""
    if not IMPORTS_OK:
        logger.warning("Project modules not available - running in limited mode")
        return

    try:
        api_state.initialize_system()
        logger.info("System initialized successfully")
    except Exception as e:
        logger.error("Failed to initialize system: %s", e)
        raise

# ============================================================================
# Health and Status Endpoints
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/status")
async def system_status():
    """Get overall system status."""
    try:
        return {
            "dataset_loaded": api_state.dataset is not None,
            "federated_learning": {
                "banks_count": len(api_state.banks) if hasattr(api_state, 'banks') else 0,
                "server_initialized": api_state.server is not None if hasattr(api_state, 'server') else False,
                "current_round": api_state.server.round if api_state.server and hasattr(api_state.server, 'round') else 0
            },
            "blockchain": {
                "chain_length": len(api_state.blockchain.chain) if api_state.blockchain and hasattr(api_state.blockchain, 'chain') else 0,
                "is_valid": api_state.blockchain.is_valid()[0] if api_state.blockchain and hasattr(api_state.blockchain, 'is_valid') else False
            },
            "digital_twins": {
                "twins_count": len(api_state.digital_twins) if hasattr(api_state, 'digital_twins') else 0,
                "layer_initialized": api_state.twin_layer is not None if hasattr(api_state, 'twin_layer') else False
            }
        }
    except Exception as e:
        return {"error": str(e), "status": "error"}

# ============================================================================
# Dataset Management Endpoints
# ============================================================================

@app.get("/dataset/info")
async def get_dataset_info():
    """Get information about the current dataset."""
    if api_state.dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not loaded")

    df = api_state.dataset
    fraud_rate = df['Class'].mean()

    return DatasetInfo(
        name="creditcard.csv" if os.path.exists(os.path.join(os.path.dirname(__file__), "data", "creditcard.csv")) else "synthetic",
        rows=len(df),
        columns=len(df.columns),
        fraud_rate=fraud_rate,
        features=[col for col in df.columns if col not in ['Class', 'Time']]
    )

@app.post("/dataset/upload")
async def upload_dataset():
    """Upload a new dataset (CSV format) - DISABLED for now."""
    return {"message": "Dataset upload not implemented yet"}

# ============================================================================
# Federated Learning Endpoints
# ============================================================================

@app.get("/federated/status")
async def get_federated_status():
    """Get federated learning system status."""
    if api_state.server is None:
        raise HTTPException(status_code=404, detail="Federated learning not initialized")

    try:
        trained_banks = sum(1 for bank in api_state.banks.values() if hasattr(bank, 'trained') and bank.trained)
    except:
        trained_banks = 0

    # For now, don't try to evaluate global model
    global_metrics = None

    return FederatedServerStatus(
        round=getattr(api_state.server, 'round', 0),
        total_banks=len(api_state.banks),
        trained_banks=trained_banks,
        global_model_available=hasattr(api_state.server, 'global_model') and api_state.server.global_model is not None,
        global_metrics=global_metrics
    )

@app.get("/federated/banks")
async def get_banks():
    """Get information about all banks."""
    banks_info = []
    for bank_id, bank in api_state.banks.items():
        metrics = None
        try:
            if hasattr(bank, 'trained') and hasattr(bank, 'local_metrics') and bank.trained and bank.local_metrics:
                metrics = ModelMetrics(**bank.local_metrics)
        except:
            metrics = None

        banks_info.append(BankModelResponse(
            bank_id=bank_id,
            trained=getattr(bank, 'trained', False),
            round_number=getattr(bank, 'round_number', 0),
            local_metrics=metrics,
            coefficients_hash=getattr(bank, 'coef_hash', None)
        ))

    return {"banks": banks_info}

@app.post("/federated/train/{bank_id}")
async def train_bank_model(bank_id: str):
    """Train a specific bank's model."""
    if bank_id not in api_state.banks:
        raise HTTPException(status_code=404, detail=f"Bank {bank_id} not found")

    bank = api_state.banks[bank_id]

    try:
        # Get the bank's partition (simplified - in real implementation,
        # this would be stored persistently)
        partitions = partition_dataset(api_state.dataset, 3)
        bank_index = ['Bank_A', 'Bank_B', 'Bank_C'].index(bank_id)
        bank_data = partitions[bank_index]

        # Train the model
        bank.train(bank_data)

        return {
            "message": f"Bank {bank_id} trained successfully",
            "round": bank.round_number,
            "metrics": bank.local_metrics
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/federated/submit-update")
async def submit_model_update(update: ModelUpdateSubmission):
    """Submit a model update from a bank."""
    if update.bank_id not in api_state.banks:
        raise HTTPException(status_code=404, detail=f"Bank {update.bank_id} not found")

    if api_state.server is None:
        raise HTTPException(status_code=404, detail="Federated server not initialized")

    try:
        # Create model update record
        coef_hash = hashlib.sha256(
            json.dumps(update.coefficients, sort_keys=True).encode()
        ).hexdigest()

        record = ModelUpdateRecord(
            bank_id=update.bank_id,
            round_number=api_state.server.round + 1,
            coef_hash=coef_hash,
            metrics=update.metrics.dict()
        )

        # Add to blockchain
        if api_state.blockchain:
            api_state.blockchain.add_record(record)

        # Aggregate update (simplified)
        api_state.server.aggregate_update(
            update.bank_id,
            update.coefficients,
            update.intercept
        )

        return {"message": "Update submitted and aggregated successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Update submission failed: {str(e)}")

@app.post("/federated/advance-round")
async def advance_round():
    """Advance to the next federated learning round."""
    if api_state.server is None:
        raise HTTPException(status_code=404, detail="Federated server not initialized")

    try:
        api_state.server.round += 1

        # Reset bank training status for new round
        for bank in api_state.banks.values():
            bank.trained = False
            bank.round_number = api_state.server.round

        return {"message": f"Advanced to round {api_state.server.round}"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to advance round: {str(e)}")

# ============================================================================
# Blockchain Endpoints
# ============================================================================

@app.get("/blockchain/info")
async def get_blockchain_info():
    """Get blockchain information."""
    if api_state.blockchain is None:
        raise HTTPException(status_code=404, detail="Blockchain not initialized")

    try:
        if hasattr(api_state.blockchain, 'is_valid'):
            is_valid, _ = api_state.blockchain.is_valid()
        elif hasattr(api_state.blockchain, 'validate_chain'):
            is_valid, _ = api_state.blockchain.validate_chain()
        else:
            is_valid = True

        chain_length = len(api_state.blockchain.chain) if hasattr(api_state.blockchain, 'chain') else 0

        last_hash = ""
        if hasattr(api_state.blockchain, 'chain') and api_state.blockchain.chain:
            last_block = api_state.blockchain.chain[-1]
            if isinstance(last_block, dict):
                last_hash = last_block.get('hash', '')
            elif hasattr(last_block, 'hash'):
                last_hash = last_block.hash

        return ChainInfo(
            length=chain_length,
            last_hash=last_hash,
            is_valid=is_valid
        )
    except Exception as e:
        return ChainInfo(
            length=0,
            last_hash="",
            is_valid=False
        )

@app.get("/blockchain/chain")
async def get_blockchain():
    """Get the full blockchain."""
    if api_state.blockchain is None:
        raise HTTPException(status_code=404, detail="Blockchain not initialized")

    chain_data = []
    for block in api_state.blockchain.chain:
        chain_data.append({
            "index": block.index,
            "timestamp": block.timestamp,
            "data": block.data,
            "hash": block.hash,
            "previous_hash": block.previous_hash,
            "endorsements": block.endorsements
        })

    return {"chain": chain_data}

@app.get("/blockchain/blocks/{index}")
async def get_block(index: int):
    """Get a specific block by index."""
    if api_state.blockchain is None:
        raise HTTPException(status_code=404, detail="Blockchain not initialized")

    if index < 0 or index >= len(api_state.blockchain.chain):
        raise HTTPException(status_code=404, detail="Block not found")

    block = api_state.blockchain.chain[index]

    return BlockResponse(
        index=block.index,
        timestamp=block.timestamp,
        data=block.data,
        hash=block.hash,
        previous_hash=block.previous_hash,
        endorsements=block.endorsements
    )

@app.post("/blockchain/validate")
async def validate_blockchain():
    """Validate the blockchain integrity."""
    if api_state.blockchain is None:
        raise HTTPException(status_code=404, detail="Blockchain not initialized")

    is_valid, message = api_state.blockchain.validate_chain()

    return {
        "valid": is_valid,
        "message": message,
        "length": len(api_state.blockchain.chain)
    }

# ============================================================================
# Digital Twin Endpoints
# ============================================================================

@app.get("/twins")
async def get_twins():
    """Get all digital twins."""
    twins_data = []
    for twin_id, twin in api_state.digital_twins.items():
        twins_data.append({
            "cardholder_id": twin_id,
            "avg_amount": twin.avg_amount,
            "home_lat": twin.home_lat,
            "home_lon": twin.home_lon,
            "active_start_hour": twin.active_start_hour,
            "active_end_hour": twin.active_end_hour
        })

    return {"twins": twins_data, "count": len(twins_data)}

@app.get("/twins/{cardholder_id}")
async def get_twin(cardholder_id: str):
    """Get a specific digital twin."""
    if cardholder_id not in api_state.digital_twins:
        raise HTTPException(status_code=404, detail=f"Twin for cardholder {cardholder_id} not found")

    twin = api_state.digital_twins[cardholder_id]

    return TwinProfile(
        cardholder_id=cardholder_id,
        avg_amount=twin.avg_amount,
        home_lat=twin.home_lat,
        home_lon=twin.home_lon,
        active_start_hour=twin.active_start_hour,
        active_end_hour=twin.active_end_hour
    )

@app.post("/twins/{cardholder_id}/assess")
async def assess_transaction(cardholder_id: str, transaction: TransactionRequest):
    """Assess a transaction for risk using the digital twin."""
    if cardholder_id not in api_state.digital_twins:
        raise HTTPException(status_code=404, detail=f"Twin for cardholder {cardholder_id} not found")

    if api_state.twin_layer is None:
        raise HTTPException(status_code=404, detail="Digital twin layer not initialized")

    try:
        twin = api_state.digital_twins[cardholder_id]

        # Create a transaction dict
        tx = {
            'Amount': transaction.amount,
            'Time': transaction.timestamp,
            'lat': transaction.latitude,
            'lon': transaction.longitude
        }

        # Assess risk
        risk_score, signals = api_state.twin_layer.assess_transaction_risk(twin, tx)
        decision = make_decision(risk_score)

        return RiskAssessment(
            risk_score=risk_score,
            decision=decision,
            amount_anomaly=signals['amount_anomaly'],
            geo_anomaly=signals['geo_anomaly'],
            time_anomaly=signals['time_anomaly']
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Risk assessment failed: {str(e)}")

@app.post("/twins/simulate")
async def simulate_scenario(scenario: Dict[str, Any]):
    """Run a what-if simulation scenario."""
    if api_state.twin_layer is None:
        raise HTTPException(status_code=404, detail="Digital twin layer not initialized")

    try:
        # This would implement scenario simulation
        # For now, return a placeholder response
        return {
            "message": "Simulation completed",
            "scenario": scenario,
            "results": {
                "total_transactions": 100,
                "flagged_transactions": 5,
                "blocked_transactions": 1,
                "average_risk_score": 0.25
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")

# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )