"""
Machine Learning model for HL7 message mapping
Pure ML approach using LSTM for structured HL7 data
"""
import sys
import os
import json
from typing import Dict, List, Tuple, Any

def debug_print(message):
    """Print debug message to stderr"""
    print(message, file=sys.stderr, flush=True)


class HL7Mapper:
    def __init__(self):
        # ML model components
        self.ml_model = None
        self.vocab = None
        self.vocab_size = 0
        self.output_fields = []
        self.max_seq_length = 200
        self.max_value_length = 128
        self.is_trained = False

    def train_bert_model(self, model_name: str = None) -> bool:
        """Train ML model for HL7 field mapping - Pure ML approach"""
        from .ml import training
        return training.train_ml_model(self, model_name)

    def predict(self, message: str, message_type: str = 'hl7') -> Tuple[Dict[str, Any], float]:
        """
        Make predictions using trained ML model - Pure ML approach.
        No hardcoded extraction logic.
        """
        from .ml import predictor
        return predictor.predict(self, message, message_type)
    
    def _detect_message_type(self, parsed_data: Dict[str, Any], raw_message: str = None) -> str:
        """Simple message type detection - delegates to predictor"""
        from .ml.predictor import detect_message_type
        return detect_message_type(parsed_data, raw_message)
    
    def save_model(self, model_name: str = None):
        """Save the trained ML model"""
        from .ml import training
        return training.save_ml_model(self, model_name)

    def load_model(self, model_name: str = None):
        """Load a trained ML model"""
        from .ml import loader
        return loader.load_ml_model(self, model_name)

    def list_available_models(self):
        """List all available trained models"""
        from .ml import loader
        return loader.list_available_models()
