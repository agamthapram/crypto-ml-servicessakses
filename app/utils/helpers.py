"""
Helper utility functions
"""

import numpy as np
import time
import re
from datetime import datetime
from typing import Optional, Callable
import asyncio


def format_timestamp(dt: datetime) -> str:
    """Format datetime to ISO string"""
    if dt is None:
        return None
    return dt.isoformat()


def validate_address(address: str, chain: str = "eth") -> bool:
    """
    Validate wallet address based on chain
    """
    if chain == "solana":
        # Solana address is base58 encoded, 32-44 characters
        import base58
        try:
            decoded = base58.b58decode(address)
            return 32 <= len(decoded) <= 44
        except:
            return False
    else:
        # Ethereum address - 0x + 40 hex chars
        return bool(re.match(r'^0x[a-fA-F0-9]{40}$', address))


def calculate_confidence(predictions: list) -> float:
    """
    Calculate confidence based on agreement between predictions
    """
    if not predictions:
        return 0.0
    
    if len(predictions) == 1:
        return 70.0
    
    # Calculate standard deviation of predictions
    std_dev = np.std(predictions)
    mean_pred = np.mean(predictions)
    
    # Confidence decreases with higher standard deviation
    if abs(mean_pred) < 1e-8:
        confidence = 50.0
    else:
        cv = std_dev / abs(mean_pred)  # Coefficient of variation
        confidence = max(0, min(100, 100 * (1 - cv)))
    
    return confidence


async def exponential_backoff(
    func: Callable,
    max_retries: int = 3,
    base_delay: float = 1.0,
    *args,
    **kwargs
):
    """
    Execute function with exponential backoff retry
    """
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            if attempt == max_retries - 1:
                raise
            
            delay = base_delay * (2 ** attempt)
            await asyncio.sleep(delay)
    
    raise last_exception