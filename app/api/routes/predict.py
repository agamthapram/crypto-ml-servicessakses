"""
Prediction endpoints for ML models
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime
import logging
import asyncio

from app.services.prediction_service import prediction_service
from app.services.data_service import data_service
from app.core.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    """Request model for single token prediction"""
    token_symbol: str = Field(..., description="Token symbol (e.g., BTC, ETH)")
    token_address: Optional[str] = Field(None, description="Token contract address")
    chain: str = Field("eth", description="Blockchain network (eth, solana)")
    horizons: Optional[List[str]] = Field(
        ["1h", "24h", "7d", "30d"],
        description="Prediction horizons"
    )
    
    @field_validator('token_symbol')
    @classmethod
    def validate_symbol(cls, v: str) -> str:
        """Validate token symbol"""
        if not v or len(v) > 20:
            raise ValueError("Invalid token symbol")
        return v.upper()
    
    @field_validator('chain')
    @classmethod
    def validate_chain(cls, v: str) -> str:
        """Validate chain"""
        if v not in ["eth", "solana"]:
            raise ValueError("Chain must be 'eth' or 'solana'")
        return v


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    tokens: List[PredictionRequest] = Field(..., max_length=10)
    parallel: bool = Field(True, description="Run predictions in parallel")


class PredictionResponse(BaseModel):
    """Response model for single prediction"""
    token_symbol: str
    token_address: Optional[str]
    chain: str
    current_price: float
    predictions: Dict[str, Dict[str, Any]]
    confidence: float
    models_used: List[str]
    prediction_time_ms: int
    timestamp: str


class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction"""
    count: int
    predictions: List[PredictionResponse]
    total_time_ms: int


@router.post("", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Generate price predictions for a single token
    
    Returns predictions for multiple time horizons (1h, 24h, 7d, 30d)
    """
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Prediction request for {request.token_symbol} on {request.chain}")
        
        # Check if models are loaded
        if not prediction_service.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Models are still loading. Please try again in a few seconds."
            )
        
        # Get current price from market data
        current_price = await data_service.get_current_price(
            request.token_symbol,
            request.token_address,
            request.chain
        )
        
        # Generate features for prediction
        features = await data_service.get_features(
            request.token_symbol,
            request.token_address,
            request.chain
        )
        
        # Make predictions for each horizon
        predictions = {}
        confidence_scores = []
        
        for horizon in request.horizons:
            try:
                result = await prediction_service.predict(
                    features=features,
                    horizon=horizon,
                    current_price=current_price
                )
                
                predictions[horizon] = {
                    "price": result["price"],
                    "change_percent": result["change_percent"],
                    "confidence": result["confidence"],
                    "direction": result["direction"]
                }
                confidence_scores.append(result["confidence"])
                
            except Exception as e:
                logger.error(f"Failed to predict {horizon}: {e}")
                predictions[horizon] = {
                    "price": current_price,
                    "change_percent": 0,
                    "confidence": 0,
                    "direction": "neutral",
                    "error": str(e)
                }
                confidence_scores.append(0)
        
        # Calculate ensemble confidence
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        # Calculate processing time
        prediction_time = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        
        return PredictionResponse(
            token_symbol=request.token_symbol,
            token_address=request.token_address,
            chain=request.chain,
            current_price=current_price,
            predictions=predictions,
            confidence=round(avg_confidence, 2),
            models_used=list(prediction_service.models.keys()),
            prediction_time_ms=prediction_time,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Generate predictions for multiple tokens in batch
    """
    start_time = datetime.utcnow()
    
    try:
        if request.parallel:
            # Run predictions in parallel
            tasks = [predict(token) for token in request.tokens]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filter out exceptions
            predictions = []
            for r in results:
                if isinstance(r, PredictionResponse):
                    predictions.append(r)
                else:
                    logger.error(f"Batch prediction failed: {r}")
        else:
            # Run sequentially
            predictions = []
            for token in request.tokens:
                try:
                    result = await predict(token)
                    predictions.append(result)
                except Exception as e:
                    logger.error(f"Failed to predict {token.token_symbol}: {e}")
        
        total_time = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        
        return BatchPredictionResponse(
            count=len(predictions),
            predictions=predictions,
            total_time_ms=total_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.post("/stream")
async def predict_stream(request: PredictionRequest):
    """
    Stream predictions (SSE) - for real-time updates
    """
    from fastapi.responses import StreamingResponse
    import asyncio
    
    async def generate():
        yield f"data: {json.dumps({'status': 'starting', 'token': request.token_symbol})}\n\n"
        
        # Simulate progressive prediction
        for horizon in ["1h", "24h", "7d", "30d"]:
            await asyncio.sleep(0.5)
            result = await prediction_service.predict_horizon(request, horizon)
            yield f"data: {json.dumps({'horizon': horizon, 'result': result})}\n\n"
        
        yield f"data: {json.dumps({'status': 'completed'})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")