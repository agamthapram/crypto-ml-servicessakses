"""Services for ML Service"""

from app.services.prediction_service import prediction_service
from app.services.data_service import data_service

__all__ = ["prediction_service", "data_service"]