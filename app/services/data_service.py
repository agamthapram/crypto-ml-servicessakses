"""
Data Service - Fetch market data for predictions
"""

import httpx
import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any
from datetime import datetime, timedelta
import os

from app.core.config import settings

logger = logging.getLogger(__name__)


class DataService:
    """
    Service for fetching market data and generating features
    """
    
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 60  # 1 minute cache
        
    async def get_current_price(
        self,
        token_symbol: str,
        token_address: Optional[str] = None,
        chain: str = "eth"
    ) -> float:
        """
        Get current price from multiple sources
        """
        cache_key = f"price_{token_symbol}_{chain}"
        
        # Check cache
        if cache_key in self.cache:
            cached = self.cache[cache_key]
            if datetime.utcnow() - cached['timestamp'] < timedelta(seconds=self.cache_ttl):
                return cached['price']
        
        # Try CoinGecko first
        price = await self._get_coingecko_price(token_symbol)
        
        if price and price > 0:
            self._cache_price(cache_key, price)
            return price
        
        # Try DEX price for tokens with address
        if token_address:
            price = await self._get_dex_price(token_address, chain)
            if price and price > 0:
                self._cache_price(cache_key, price)
                return price
        
        # Fallback to known prices
        price = self._get_known_price(token_symbol)
        self._cache_price(cache_key, price)
        return price
    
    async def _get_coingecko_price(self, token_symbol: str) -> Optional[float]:
        """Get price from CoinGecko"""
        try:
            # Map symbol to CoinGecko ID
            coin_id_map = {
                "BTC": "bitcoin",
                "ETH": "ethereum",
                "SOL": "solana",
                "BNB": "binancecoin",
                "UNI": "uniswap",
                "DOGE": "dogecoin",
                "ADA": "cardano",
                "XRP": "ripple"
            }
            
            coin_id = coin_id_map.get(token_symbol.upper())
            if not coin_id:
                return None
            
            url = "https://api.coingecko.com/api/v3/simple/price"
            params = {
                "ids": coin_id,
                "vs_currencies": "usd"
            }
            
            headers = {}
            if settings.COINGECKO_API_KEY:
                headers["x-cg-demo-api-key"] = settings.COINGECKO_API_KEY
            
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, params=params, headers=headers)
                
                if response.status_code == 200:
                    data = response.json()
                    return float(data.get(coin_id, {}).get("usd", 0))
                    
        except Exception as e:
            logger.debug(f"CoinGecko price failed: {e}")
        
        return None
    
    async def _get_dex_price(self, token_address: str, chain: str) -> Optional[float]:
        """Get price from DEX via DexScreener"""
        try:
            url = f"https://api.dexscreener.com/latest/dex/tokens/{token_address}"
            
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url)
                
                if response.status_code == 200:
                    data = response.json()
                    pairs = data.get("pairs", [])
                    
                    if pairs:
                        # Filter by chain
                        chain_map = {"eth": "ethereum", "solana": "solana"}
                        target_chain = chain_map.get(chain, chain)
                        
                        for pair in pairs:
                            if pair.get("chainId") == target_chain:
                                price = float(pair.get("priceUsd", 0))
                                if price > 0:
                                    return price
                        
                        # Return first pair if no chain match
                        return float(pairs[0].get("priceUsd", 0))
                        
        except Exception as e:
            logger.debug(f"DEX price failed: {e}")
        
        return None
    
    def _get_known_price(self, token_symbol: str) -> float:
        """Get price from known tokens database"""
        symbol = token_symbol.upper()
        
        # Known prices for popular tokens
        known_prices = {
            "BTC": 65000.0,
            "ETH": 3500.0,
            "SOL": 150.0,
            "BNB": 600.0,
            "UNI": 8.5,
            "BONK": 0.00002453,
            "DOGE": 0.15,
            "ADA": 0.45,
            "XRP": 0.5,
            "LINK": 18.0,
            "AVAX": 35.0,
            "MATIC": 0.8
        }
        
        return known_prices.get(symbol, 1.0)
    
    async def get_features(
        self,
        token_symbol: str,
        token_address: Optional[str] = None,
        chain: str = "eth"
    ) -> np.ndarray:
        """
        Generate feature vector for prediction
        Returns 8-dimensional feature vector
        """
        try:
            # Get historical data
            ohlcv = await self._get_historical_data(token_symbol, chain)
            
            if not ohlcv or len(ohlcv) < 50:
                # Generate synthetic features
                return self._generate_synthetic_features()
            
            # Convert to DataFrame
            import pandas as pd
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # Calculate features
            features = []
            
            # 1. Returns (last 24h)
            if len(df) >= 24:
                returns = (df['close'].iloc[-1] - df['close'].iloc[-25]) / df['close'].iloc[-25]
                features.append(float(returns))
            else:
                features.append(0.0)
            
            # 2. RSI (14 periods)
            rsi = self._calculate_rsi(df['close'].values)
            features.append(float(rsi))
            
            # 3. Volatility (20 periods)
            if len(df) >= 20:
                returns_series = df['close'].pct_change().values[-20:]
                volatility = np.std(returns_series)
                features.append(float(volatility))
            else:
                features.append(0.02)
            
            # 4. Volume ratio
            if len(df) >= 20:
                avg_volume = np.mean(df['volume'].values[-21:-1])
                current_volume = df['volume'].values[-1]
                volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
                features.append(float(min(volume_ratio, 10)))
            else:
                features.append(1.0)
            
            # 5. SMA 7
            if len(df) >= 7:
                sma_7 = np.mean(df['close'].values[-7:])
                features.append(float(sma_7))
            else:
                features.append(features[0])
            
            # 6. SMA 25
            if len(df) >= 25:
                sma_25 = np.mean(df['close'].values[-25:])
                features.append(float(sma_25))
            else:
                features.append(features[0])
            
            # 7. Price to SMA7 ratio
            if features[4] > 0:
                price_to_sma7 = df['close'].values[-1] / features[4] - 1
                features.append(float(price_to_sma7))
            else:
                features.append(0.0)
            
            # 8. Log returns
            if len(df) >= 2:
                log_returns = np.log(df['close'].values[-1] / df['close'].values[-2])
                features.append(float(log_returns))
            else:
                features.append(0.0)
            
            # Convert to numpy array and reshape for model
            features_array = np.array(features, dtype=np.float32).reshape(1, -1)
            
            return features_array
            
        except Exception as e:
            logger.error(f"Feature generation failed: {e}")
            return self._generate_synthetic_features()
    
    async def _get_historical_data(self, token_symbol: str, chain: str) -> list:
        """Get historical OHLCV data"""
        try:
            url = "https://api.binance.com/api/v3/klines"
            params = {
                "symbol": f"{token_symbol.upper()}USDT",
                "interval": "1h",
                "limit": 100
            }
            
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    return data
                    
        except Exception as e:
            logger.debug(f"Historical data fetch failed: {e}")
        
        return []
    
    def _calculate_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        """Calculate RSI indicator"""
        if len(prices) < period + 1:
            return 50.0
        
        deltas = np.diff(prices)
        gain = np.where(deltas > 0, deltas, 0)
        loss = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gain[-period:])
        avg_loss = np.mean(loss[-period:])
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _generate_synthetic_features(self) -> np.ndarray:
        """Generate synthetic feature vector"""
        # Default features: returns=0, rsi=50, vol=0.02, vol_ratio=1, 
        # sma7=1, sma25=1, price_to_sma7=0, log_returns=0
        features = np.array([0.0, 50.0, 0.02, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        return features.reshape(1, -1)
    
    def _cache_price(self, key: str, price: float):
        """Cache price data"""
        self.cache[key] = {
            'price': price,
            'timestamp': datetime.utcnow()
        }


# Singleton instance
data_service = DataService()