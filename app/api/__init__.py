"""API routes for ML Service"""

from app.api.routes import predict, health, models

__all__ = ["predict", "health", "models"]