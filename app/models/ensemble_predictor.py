"""
Ensemble Predictor - Combines multiple models for better accuracy
"""

import numpy as np
import torch
import json
import os
from typing import Dict, List, Optional, Any
import logging

from app.core.config import settings

logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Ensemble of multiple prediction models
    """
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path or settings.MODEL_PATH
        self.models = {}
        self.weights = {}
        self.input_dim = settings.INPUT_DIM
        
        os.makedirs(self.model_path, exist_ok=True)
        self._load_metadata()
        
        logger.info(f"EnsemblePredictor initialized (input_dim={self.input_dim})")
    
    def _load_metadata(self):
        """Load ensemble metadata"""
        meta_path = os.path.join(self.model_path, 'ensemble_metadata.json')
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    metadata = json.load(f)
                    self.weights = metadata.get('weights', {})
                    
                    for model_name in metadata.get('models', []):
                        self.models[model_name] = {'loaded': False}
                        
                logger.info(f"Loaded metadata: {list(self.models.keys())}")
            except Exception as e:
                logger.error(f"Failed to load metadata: {e}")
    
    def predict(self, features: np.ndarray, horizon: str = '24h') -> Dict[str, Any]:
        """
        Make prediction using ensemble of models
        
        Args:
            features: Feature matrix (batch, seq_len, input_dim) or (seq_len, input_dim)
            horizon: Prediction horizon (e.g., '1h', '24h', '168h')
        
        Returns:
            Dictionary with prediction results
        """
        predictions = []
        weights = []
        individual = {}
        
        # Validate feature dimensions
        if len(features.shape) == 2:
            if features.shape[-1] != self.input_dim:
                features = features[:, :self.input_dim]
        elif len(features.shape) == 3:
            if features.shape[-1] != self.input_dim:
                features = features[..., :self.input_dim]
        
        # Try LSTM if available
        if 'lstm' in self.models and self.models['lstm'].get('loaded', False):
            try:
                model = self.models['lstm']['model']
                model.eval()
                
                with torch.no_grad():
                    # Prepare input
                    if len(features.shape) == 2:
                        if features.shape[0] > 1:
                            X = torch.FloatTensor(features).unsqueeze(0)
                        else:
                            X = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)
                    else:
                        X = torch.FloatTensor(features)
                    
                    pred_dict = model(X)
                    pred_key = f'pred_{horizon}'
                    pred = pred_dict.get(pred_key, torch.tensor(0.0)).item()
                    
                    predictions.append(pred)
                    weight = self.weights.get('lstm', 1.0)
                    weights.append(weight)
                    individual['lstm'] = float(pred)
                    
            except Exception as e:
                logger.error(f"LSTM prediction failed: {e}")
        
        # Try XGBoost if available
        if 'xgboost' in self.models and self.models['xgboost'].get('loaded', False):
            try:
                # For XGBoost, take last timestep
                if len(features.shape) == 3:
                    X_flat = features[:, -1, :]
                else:
                    X_flat = features[-1:, :] if len(features.shape) == 2 else features
                
                pred = self.models['xgboost']['model'].predict(X_flat)[0]
                
                predictions.append(pred)
                weight = self.weights.get('xgboost', 1.0)
                weights.append(weight)
                individual['xgboost'] = float(pred)
                
            except Exception as e:
                logger.error(f"XGBoost prediction failed: {e}")
        
        # If no predictions, generate fallback
        if not predictions:
            logger.warning("No model predictions available")
            return {
                'prediction': 0.0,
                'confidence': 0.0,
                'individual': {}
            }
        
        # Weighted average
        weights = np.array(weights) / np.sum(weights)
        ensemble_pred = np.average(predictions, weights=weights)
        
        # Confidence based on agreement between models
        if len(predictions) > 1:
            std_pred = np.std(predictions)
            confidence = max(0, min(100, 100 * (1 - min(std_pred / (abs(ensemble_pred) + 1e-8), 1))))
        else:
            confidence = 70.0
        
        return {
            'prediction': float(ensemble_pred),
            'confidence': float(confidence),
            'individual': individual
        }
    
    def add_model(self, name: str, model: Any, weight: float = 1.0):
        """Add a model to the ensemble"""
        self.models[name] = {'model': model, 'loaded': True}
        self.weights[name] = weight
        logger.info(f"Added model '{name}' to ensemble (weight={weight})")
    
    def save_models(self):
        """Save ensemble metadata"""
        metadata = {
            'weights': self.weights,
            'models': list(self.models.keys()),
            'input_dim': self.input_dim
        }
        
        meta_path = os.path.join(self.model_path, 'ensemble_metadata.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Ensemble metadata saved to {meta_path}")