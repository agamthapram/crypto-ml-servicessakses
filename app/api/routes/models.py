"""
Model management endpoints
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any
import logging
import os

from app.services.prediction_service import prediction_service
from app.core.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("")
async def list_models():
    """
    List all available models and their status
    """
    return {
        "models": await prediction_service.get_available_models(),
        "loaded_models": list(prediction_service.models.keys()),
        "is_loaded": prediction_service.is_loaded,
        "model_path": settings.MODEL_PATH
    }


@router.get("/{model_name}")
async def get_model_info(model_name: str):
    """
    Get detailed information about a specific model
    """
    if model_name not in prediction_service.models:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    model_info = prediction_service.models[model_name]
    
    return {
        "name": model_name,
        "type": model_info.get("type", "unknown"),
        "loaded": True,
        "version": model_info.get("version", "1.0"),
        "input_dim": model_info.get("input_dim", settings.INPUT_DIM),
        "horizons": settings.PREDICTION_HORIZONS
    }


@router.post("/reload")
async def reload_models(background_tasks: BackgroundTasks):
    """
    Reload all models (for model updates)
    """
    background_tasks.add_task(prediction_service.load_models)
    
    return {
        "status": "reloading",
        "message": "Models are being reloaded in the background"
    }


@router.get("/status")
async def model_status():
    """
    Get detailed model status
    """
    return {
        "is_loaded": prediction_service.is_loaded,
        "models": {
            name: {
                "type": info.get("type", "unknown"),
                "version": info.get("version", "1.0"),
                "loaded_at": info.get("loaded_at")
            }
            for name, info in prediction_service.models.items()
        },
        "device": prediction_service.device,
        "batch_size": settings.BATCH_SIZE
    }