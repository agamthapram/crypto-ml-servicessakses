"""
LSTM Model with Attention Mechanism for Time Series Prediction
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class AttentionLayer(nn.Module):
    """Attention mechanism for LSTM"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1, bias=False)
    
    def forward(self, lstm_outputs):
        # lstm_outputs: (batch, seq_len, hidden_dim)
        attention_weights = torch.softmax(
            self.attention(lstm_outputs).squeeze(-1), 
            dim=1
        )
        weighted_output = torch.bmm(
            attention_weights.unsqueeze(1), 
            lstm_outputs
        ).squeeze(1)
        return weighted_output, attention_weights


class LSTMPredictor(nn.Module):
    """
    LSTM Model with:
    - Bidirectional LSTM
    - Attention mechanism
    - Multiple prediction heads
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        output_horizons: List[int] = [1, 24, 168, 720]
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_horizons = output_horizons
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention
        self.attention = AttentionLayer(hidden_dim * 2)
        
        # Feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Prediction heads for different horizons
        self.prediction_heads = nn.ModuleDict({
            str(h): nn.Linear(hidden_dim // 2, 1)
            for h in output_horizons
        })
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self, x, return_attention=False):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Attention
        attended, attention_weights = self.attention(lstm_out)
        
        # Features
        features = self.feature_extractor(attended)
        
        # Predictions
        predictions = {}
        for h in self.output_horizons:
            predictions[f'pred_{h}h'] = self.prediction_heads[str(h)](features)
        
        if return_attention:
            predictions['attention'] = attention_weights
        
        return predictions