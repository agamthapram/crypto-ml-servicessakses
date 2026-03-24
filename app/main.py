"""
Crypto ML Service - Main Application
AI-powered price prediction for cryptocurrencies using LSTM, XGBoost, and Ensemble models
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import os
import time
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.logger import setup_logging
from app.api.routes import predict, health, models

# Setup logging
setup_logging(
    log_level=settings.LOG_LEVEL,
    json_format=settings.ENVIRONMENT == "production"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events"""
    # Startup
    logger.info("=" * 60)
    logger.info(f"🚀 Starting Crypto ML Service v{settings.APP_VERSION}")
    logger.info(f"   Environment: {settings.ENVIRONMENT}")
    logger.info(f"   Model Path: {settings.MODEL_PATH}")
    logger.info("=" * 60)
    
    # Load models
    from app.services.prediction_service import prediction_service
    await prediction_service.load_models()
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down Crypto ML Service...")
    await prediction_service.cleanup()


# Create FastAPI app
app = FastAPI(
    title="Crypto ML Service",
    description="AI-powered cryptocurrency price prediction service",
    version=settings.APP_VERSION,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request, call_next):
    """Log all requests"""
    start_time = time.time()
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.3f}s"
    )
    
    return response


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": time.time()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "status_code": 500,
            "timestamp": time.time()
        }
    )


# Include routers
app.include_router(health.router, prefix="", tags=["health"])
app.include_router(predict.router, prefix="/predict", tags=["prediction"])
app.include_router(models.router, prefix="/models", tags=["models"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Crypto ML Service",
        "version": settings.APP_VERSION,
        "status": "operational",
        "models": await prediction_service.get_available_models(),
        "endpoints": {
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "models": "/models",
            "health": "/health",
            "docs": "/docs"
        }
    }


# Import for runtime
from app.services.prediction_service import prediction_service