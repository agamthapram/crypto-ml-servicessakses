# Crypto ML Service

AI-powered cryptocurrency price prediction service using LSTM, Transformer, and Ensemble models.

## Features

- 🔮 Multi-horizon predictions (1h, 24h, 7d, 30d)
- 🤖 Ensemble of LSTM, XGBoost, and Transformer models
- 📊 Real-time market data from CoinGecko and DEX
- 🚀 Deployed on Railway with unlimited storage

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Service information |
| `/health` | GET | Health check |
| `/predict` | POST | Single token prediction |
| `/predict/batch` | POST | Batch predictions |
| `/models` | GET | List available models |
| `/models/reload` | POST | Reload models |

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements-ml.txt

# Run server
uvicorn app.main:app --reload --port 8000

# Test
curl http://localhost:8000/health