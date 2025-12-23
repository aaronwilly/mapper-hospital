"""
Model loading functionality for ML models
"""
import os
import json
import torch
from typing import List, Dict, Optional
from datetime import datetime

from .hl7_models import HL7AttentionModel, TORCH_AVAILABLE


def find_latest_model() -> Optional[str]:
    """Find the latest trained model"""
    try:
        if not os.path.exists('models'):
            return None
        
        models = []
        for item in os.listdir('models'):
            model_dir = os.path.join('models', item)
            if os.path.isdir(model_dir):
                metadata_path = os.path.join(model_dir, 'metadata.json')
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    models.append((item, metadata.get('created_at', '')))
        
        if not models:
            return None
        
        models.sort(key=lambda x: x[1], reverse=True)
        return models[0][0]
        
    except Exception as e:
        print(f"Error finding latest model: {e}")
        return None


def list_available_models() -> List[Dict]:
    """List all available trained models"""
    models = []
    
    try:
        if not os.path.exists('models'):
            return models
        
        for item in os.listdir('models'):
            model_dir = os.path.join('models', item)
            if os.path.isdir(model_dir):
                metadata_path = os.path.join(model_dir, 'metadata.json')
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    models.append({
                        'name': item,
                        'created_at': metadata.get('created_at', 'Unknown'),
                        'model_type': metadata.get('model_type', 'Unknown'),
                        'num_output_fields': metadata.get('num_output_fields', 0)
                    })
        
        models.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        
    except Exception as e:
        print(f"Error listing models: {e}")
    
    return models


def load_ml_model(mapper_instance, model_name: str = None) -> bool:
    """Load a trained ML model from models folder"""
    if not TORCH_AVAILABLE:
        print("PyTorch not available. Cannot load model.")
        return False
    
    try:
        if model_name is None:
            model_name = find_latest_model()
            if model_name is None:
                print("No trained models found")
                return False
        
        model_dir = os.path.join('models', model_name)
        if not os.path.exists(model_dir):
            print(f"Model directory not found: {model_dir}")
            return False
        
        # Load metadata
        metadata_path = os.path.join(model_dir, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"Loading model: {metadata.get('model_name', model_name)}")
            print(f"Created: {metadata.get('created_at', 'Unknown')}")
        else:
            print(f"Loading model: {model_name}")
        
        # Load output fields
        fields_path = os.path.join(model_dir, 'output_fields.json')
        if os.path.exists(fields_path):
            with open(fields_path, 'r') as f:
                mapper_instance.output_fields = json.load(f)
        else:
            print("Warning: output_fields.json not found")
            return False
        
        # Load vocabulary
        vocab_path = os.path.join(model_dir, 'vocab.json')
        if os.path.exists(vocab_path):
            with open(vocab_path, 'r') as f:
                mapper_instance.vocab = json.load(f)
                mapper_instance.vocab_size = len(mapper_instance.vocab)
        else:
            print("Warning: vocab.json not found")
            return False
        
        # Load model parameters from metadata
        mapper_instance.max_seq_length = metadata.get('max_seq_length', 200)
        mapper_instance.max_value_length = metadata.get('max_value_length', 128)
        
        # Initialize model
        mapper_instance.ml_model = HL7AttentionModel(
            num_output_fields=mapper_instance.output_fields,
            vocab_size=mapper_instance.vocab_size,
            embedding_dim=256,
            hidden_dim=512,
            num_layers=2,
            max_value_length=mapper_instance.max_value_length
        )
        
        # Load model state
        model_path = os.path.join(model_dir, 'model.pt')
        state_dict = torch.load(model_path, map_location='cpu')
        
        # Try to load with strict=True first
        try:
            mapper_instance.ml_model.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            # If there's a mismatch (e.g., architecture changed), filter out mismatched keys
            print(f"Warning: Some model layers have size mismatches. Attempting partial load...")
            
            # Get the current model's state dict to compare sizes
            model_state = mapper_instance.ml_model.state_dict()
            
            # Filter out keys with size mismatches
            filtered_state_dict = {}
            skipped_keys = []
            
            for key, value in state_dict.items():
                if key in model_state:
                    # Check if sizes match
                    if model_state[key].shape == value.shape:
                        filtered_state_dict[key] = value
                    else:
                        skipped_keys.append(key)
                else:
                    # Key not in current model, skip it
                    skipped_keys.append(key)
            
            # Load the filtered state dict
            missing_keys, unexpected_keys = mapper_instance.ml_model.load_state_dict(filtered_state_dict, strict=False)
            
            if skipped_keys:
                print(f"Warning: Skipped {len(skipped_keys)} layers due to size mismatches:")
                for key in skipped_keys[:5]:  # Show first 5
                    print(f"  - {key} (saved: {state_dict[key].shape}, current: {model_state[key].shape if key in model_state else 'N/A'})")
                if len(skipped_keys) > 5:
                    print(f"  ... and {len(skipped_keys) - 5} more")
            
            if missing_keys:
                print(f"Warning: {len(missing_keys)} layers were not found in saved model (using random initialization)")
            if unexpected_keys:
                print(f"Warning: Found {len(unexpected_keys)} unexpected keys in saved model (ignored)")
        
        mapper_instance.ml_model.eval()
        
        mapper_instance.is_trained = True
        print(f"ML model loaded successfully from {model_dir}")
        return True
        
    except Exception as e:
        print(f"Failed to load ML model: {e}")
        import traceback
        print(traceback.format_exc())
        return False
