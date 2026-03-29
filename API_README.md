# FGCU Federated Learning Fraud Detection API

A comprehensive REST API for the federated learning fraud detection system with blockchain trust and digital twin layers.

## Overview

This API provides endpoints to interact with all components of the FGCU security project:

- **Federated Learning**: Train and aggregate machine learning models across multiple banks
- **Blockchain Trust Layer**: Immutable ledger for model updates and endorsements
- **Digital Twin Layer**: Behavioral modeling and risk assessment for cardholders
- **Data Management**: Dataset handling and statistics

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Running the API

```bash
# Start the API server
python api.py

# API will be available at http://localhost:8000
# Interactive documentation at http://localhost:8000/docs
```

## API Endpoints

### Health and Status

#### `GET /health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-03-28T10:25:04.654155"
}
```

#### `GET /status`
Get overall system status.

**Response:**
```json
{
  "dataset_loaded": true,
  "federated_learning": {
    "banks_count": 3,
    "server_initialized": true,
    "current_round": 0
  },
  "blockchain": {
    "chain_length": 1,
    "is_valid": true
  },
  "digital_twins": {
    "twins_count": 0,
    "layer_initialized": false
  }
}
```

### Dataset Management

#### `GET /dataset/info`
Get information about the current dataset.

**Response:**
```json
{
  "name": "synthetic",
  "rows": 10000,
  "columns": 31,
  "fraud_rate": 0.0017,
  "features": ["V1", "V2", ..., "Amount"]
}
```

#### `POST /dataset/upload`
Upload a new dataset (CSV format). Currently disabled for demo.

### Federated Learning

#### `GET /federated/status`
Get federated learning system status.

**Response:**
```json
{
  "round": 0,
  "total_banks": 3,
  "trained_banks": 0,
  "global_model_available": false,
  "global_metrics": null
}
```

#### `GET /federated/banks`
Get information about all banks.

**Response:**
```json
{
  "banks": [
    {
      "bank_id": "Bank_A",
      "trained": false,
      "round_number": 0,
      "local_metrics": null,
      "coefficients_hash": null
    }
  ]
}
```

#### `POST /federated/train/{bank_id}`
Train a specific bank's model.

**Parameters:**
- `bank_id`: Bank identifier (Bank_A, Bank_B, Bank_C)

**Response:**
```json
{
  "message": "Bank Bank_A trained successfully",
  "round": 1,
  "metrics": {
    "accuracy": 0.95,
    "f1_score": 0.92,
    "recall": 0.88
  }
}
```

#### `POST /federated/submit-update`
Submit a model update from a bank.

**Request Body:**
```json
{
  "bank_id": "Bank_A",
  "coefficients": [0.1, 0.2, ...],
  "intercept": 0.5,
  "metrics": {
    "accuracy": 0.95,
    "f1_score": 0.92,
    "recall": 0.88
  }
}
```

#### `POST /federated/advance-round`
Advance to the next federated learning round.

### Blockchain

#### `GET /blockchain/info`
Get blockchain information.

**Response:**
```json
{
  "length": 1,
  "last_hash": "0a89fda5dce70cd1b8941a907aa403b1703c8ff079e1083137403c1466042ca6",
  "is_valid": true
}
```

#### `GET /blockchain/chain`
Get the full blockchain.

**Response:**
```json
{
  "chain": [
    {
      "index": 0,
      "timestamp": 1700000000.0,
      "data": {"message": "Genesis Block"},
      "hash": "...",
      "previous_hash": "0"*64,
      "endorsements": []
    }
  ]
}
```

#### `GET /blockchain/blocks/{index}`
Get a specific block by index.

#### `POST /blockchain/validate`
Validate the blockchain integrity.

### Digital Twins

#### `GET /twins`
Get all digital twins.

**Response:**
```json
{
  "twins": [
    {
      "cardholder_id": "123",
      "avg_amount": 100.0,
      "home_lat": 28.5,
      "home_lon": -81.3,
      "active_start_hour": 9,
      "active_end_hour": 17
    }
  ],
  "count": 1
}
```

#### `GET /twins/{cardholder_id}`
Get a specific digital twin.

#### `POST /twins/{cardholder_id}/assess`
Assess a transaction for risk using the digital twin.

**Request Body:**
```json
{
  "cardholder_id": "123",
  "amount": 500.0,
  "timestamp": 1700000000.0,
  "latitude": 28.5,
  "longitude": -81.3
}
```

**Response:**
```json
{
  "risk_score": 0.25,
  "decision": "Approved",
  "amount_anomaly": 0.1,
  "geo_anomaly": 0.05,
  "time_anomaly": 0.1
}
```

#### `POST /twins/simulate`
Run a what-if simulation scenario.

## Architecture

The API is built with FastAPI and provides:

- **Automatic API documentation** at `/docs`
- **Type validation** using Pydantic models
- **Async support** for high performance
- **Error handling** with appropriate HTTP status codes
- **Graceful degradation** when components are unavailable

## Components

### Federated Learning Layer
- **BankModel**: Local logistic regression models for each bank
- **FederatedServer**: Central server for model aggregation
- **FedAvg**: Federated averaging algorithm implementation

### Blockchain Trust Layer
- **Block**: Immutable blocks containing model update records
- **Blockchain**: Chain of blocks with validation
- **Peer**: Network peers for endorsement

### Digital Twin Layer
- **CardholderTwin**: Behavioral profiles for cardholders
- **DigitalTwinLayer**: Risk assessment engine
- **Transaction Analysis**: Real-time fraud detection

## Development

### Project Structure
```
.
├── api.py                 # Main API application
├── app.py                 # CLI application
├── peer_node/            # Blockchain peer implementation
├── research_task_1/      # Federated learning
├── research_task_2/      # Blockchain
├── research_task_3/      # Digital twins
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

### Running Tests
```bash
pytest tests/
```

### Docker Deployment
```bash
# Build the image
docker build -t fgcusecurity/api .

# Run the container
docker run -p 8000:8000 fgcusecurity/api
```

## Security Considerations

- **Data Privacy**: No raw transaction data is shared between banks
- **Model Security**: Cryptographic signatures ensure update integrity
- **Access Control**: API endpoints may require authentication in production
- **Rate Limiting**: Consider implementing rate limits for production use

## Contributing

1. Follow the existing code style and patterns
2. Add tests for new endpoints
3. Update documentation for API changes
4. Ensure backward compatibility

## License

This project is part of the FGCU Cyber Security curriculum.