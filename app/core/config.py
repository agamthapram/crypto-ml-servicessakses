"""
Configuration management for ML Service
"""

import os
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings"""
    
    # App Config
    APP_NAME: str = "Crypto ML Service"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field("development", env="ENVIRONMENT")
    DEBUG: bool = Field(False, env="DEBUG")
    LOG_LEVEL: str = Field("INFO", env="LOG_LEVEL")
    
    # Model Config
    MODEL_PATH: str = Field("app/models/saved", env="MODEL_PATH")
    USE_GPU: bool = Field(False, env="USE_GPU")
    BATCH_SIZE: int = Field(32, env="BATCH_SIZE")
    SEQUENCE_LENGTH: int = 30
    INPUT_DIM: int = 8
    
    # Prediction Horizons (hours)
    PREDICTION_HORIZONS: List[int] = [1, 24, 168, 720]  # 1h, 24h, 7d, 30d
    
    # Cache
    CACHE_TTL_SECONDS: int = Field(300, env="CACHE_TTL_SECONDS")
    MAX_CACHE_SIZE: int = Field(1000, env="MAX_CACHE_SIZE")
    
    # API Keys
    COINGECKO_API_KEY: Optional[str] = Field(None, env="COINGECKO_API_KEY")
    HELIUS_API_KEY: Optional[str] = Field(None, env="HELIUS_API_KEY")
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "https://api.fullbackend.com",
        "https://crypto-ai-api.vercel.app",
        "http://localhost:3000",
        "http://localhost:8000"
    ]
    
    # Performance
    MODEL_TIMEOUT_SECONDS: int = 30
    MAX_CONCURRENT_PREDICTIONS: int = 10
    
    @field_validator("ENVIRONMENT")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        """Validate environment value"""
        allowed = ["development", "staging", "production"]
        if v not in allowed:
            raise ValueError(f"Environment must be one of {allowed}")
        return v
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="allow"
    )


settings = Settings()