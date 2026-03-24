"""
Feature Engineering for Crypto Price Prediction
Generates features from OHLCV data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for time series prediction
    """
    
    def __init__(self):
        # 8 core features used in training
        self.core_features = [
            'returns', 'rsi', 'volatility', 'volume_ratio',
            'sma_7', 'sma_25', 'price_to_sma7', 'log_returns'
        ]
        self.feature_names = self.core_features.copy()
    
    def generate_features(
        self,
        ohlcv_df: pd.DataFrame,
        onchain_data: Optional[Dict] = None,
        social_data: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Generate features from price data
        
        Args:
            ohlcv_df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            onchain_data: Optional on-chain metrics
            social_data: Optional social sentiment data
        
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Generating features from {len(ohlcv_df)} rows")
        
        if ohlcv_df.empty:
            logger.error("Empty DataFrame provided")
            return pd.DataFrame()
        
        df = ohlcv_df.copy()
        
        # Ensure we have required columns
        required_cols = ['close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                logger.error(f"Missing required column: {col}")
                return pd.DataFrame()
        
        # === 8 CORE FEATURES ===
        
        # 1. returns
        df['returns'] = df['close'].pct_change()
        
        # 2. log_returns
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # 3. sma_7 (7-period moving average)
        df['sma_7'] = df['close'].rolling(7).mean()
        
        # 4. sma_25
        df['sma_25'] = df['close'].rolling(25).mean()
        
        # 5. price_to_sma7 (percentage difference)
        df['price_to_sma7'] = df['close'] / df['sma_7'] - 1
        
        # 6. volatility (20-period standard deviation of returns)
        df['volatility'] = df['returns'].rolling(20).std()
        
        # 7. volume_ratio
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        df['volume_ratio'] = df['volume_ratio'].fillna(1.0)
        df['volume_ratio'] = df['volume_ratio'].clip(0, 10)
        
        # 8. rsi (14-period Relative Strength Index)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Fill NaN values
        df['rsi'] = df['rsi'].fillna(50)
        df['volatility'] = df['volatility'].fillna(0.02)
        df['returns'] = df['returns'].fillna(0)
        df['log_returns'] = df['log_returns'].fillna(0)
        df['price_to_sma7'] = df['price_to_sma7'].fillna(0)
        
        # Target columns (for training)
        df['target_1d'] = df['close'].shift(-1) / df['close'] - 1
        df['target_7d'] = df['close'].shift(-7) / df['close'] - 1
        
        # Drop rows with NaN in core features
        original_len = len(df)
        df = df.dropna(subset=self.core_features)
        
        logger.info(f"Generated {len(self.core_features)} features, {len(df)}/{original_len} rows")
        
        return df