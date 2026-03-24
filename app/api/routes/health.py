"""
Health check endpoints for monitoring
"""

from fastapi import APIRouter
import time
import psutil
import os
from datetime import datetime

router = APIRouter()


@router.get("/health")
async def health_check():
    """
    Health check endpoint with system metrics
    """
    # Get process info
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
    cpu_usage = process.cpu_percent(interval=0.1)
    
    # Get disk usage
    disk = psutil.disk_usage('/')
    
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "crypto-ml-service",
        "version": "1.0.0",
        "metrics": {
            "memory_mb": round(memory_usage, 2),
            "cpu_percent": cpu_usage,
            "disk_free_gb": round(disk.free / 1024 / 1024 / 1024, 2),
            "disk_percent": disk.percent
        },
        "models_loaded": await get_models_status()
    }


async def get_models_status():
    """Get status of loaded models"""
    try:
        from app.services.prediction_service import prediction_service
        return {
            "loaded": prediction_service.is_loaded,
            "models": list(prediction_service.models.keys())
        }
    except:
        return {"loaded": False, "models": []}


@router.get("/health/readiness")
async def readiness_check():
    """
    Readiness probe for Kubernetes
    """
    from app.services.prediction_service import prediction_service
    
    if not prediction_service.is_loaded:
        return {
            "status": "not_ready",
            "reason": "models_not_loaded"
        }
    
    return {"status": "ready"}


@router.get("/health/liveness")
async def liveness_check():
    """
    Liveness probe for Kubernetes
    """
    return {"status": "alive"}