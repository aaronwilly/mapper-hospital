"""
Prediction functionality for HL7 Mapper - Pure ML Approach
"""
from typing import Dict, Any, Tuple
import json
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from .utils import debug_print, find_segment_key, get_segment


def detect_message_type(parsed_data: Dict[str, Any], raw_message: str = None) -> str:
    """
    Simple message type detection - just reads MSH segment.
    Pure ML approach - no hardcoded pattern matching.
    The model should learn to handle different message types.
    """
    msh = get_segment(parsed_data, "MSH")
    
    if not msh or "field_8" not in msh:
        return "ORU"  # Default
    
    msg_type = msh["field_8"]
    
    # Simple extraction - just get the first part before ^
    if isinstance(msg_type, list) and len(msg_type) > 0:
        msg_code = str(msg_type[0]).upper()
    elif isinstance(msg_type, str):
        msg_code = msg_type.split('^')[0].upper() if '^' in msg_type else msg_type.upper()
    else:
        return "ORU"
    
    # Simple check - just ORU or ADT
    if msg_code.startswith("ADT"):
        return "ADT"
    elif msg_code.startswith("ORU"):
        return "ORU"
    
    return "ORU"  # Default


def extract_features_for_ml(parsed_data: Dict[str, Any]) -> list:
    """
    Extract features from parsed HL7 data for ML model input.
    Consistent feature generation for both training and inference.
    """
    features = []
    
    # Extract key information from each segment
    for segment_name, segments in parsed_data.items():
        if not segments:
            continue
        
        # Process first segment of each type
        segment = segments[0]
        for field_name, field_value in segment.items():
            if field_value and str(field_value).strip():
                # Format: segment_name_field_name=value
                if isinstance(field_value, list):
                    value_str = '^'.join(str(v) for v in field_value if v)
                else:
                    value_str = str(field_value)
                features.append(f"{segment_name}_{field_name}={value_str}")
    
    return features


def tokenize_features(features: list, vocab: Dict[str, int], max_seq_length: int = 200) -> list:
    """Tokenize feature list into token IDs"""
    feature_str = " ".join(features)
    
    tokens = []
    for char in feature_str[:max_seq_length]:
        if char in vocab:
            tokens.append(vocab[char])
        else:
            tokens.append(vocab.get('<UNK>', 1))
    
    # Pad or truncate
    if len(tokens) < max_seq_length:
        tokens.extend([0] * (max_seq_length - len(tokens)))
    else:
        tokens = tokens[:max_seq_length]
    
    return tokens


def decode_field_value(value_logits: torch.Tensor, vocab: Dict[str, int], reverse_vocab: Dict[int, str], temperature: float = 0.8) -> str:
    """
    Decode model predictions (logits) to actual field value string.
    Uses temperature sampling for more stable decoding.
    
    Args:
        value_logits: [max_value_length, vocab_size] - model predictions
        vocab: character to token ID mapping
        reverse_vocab: token ID to character mapping
        temperature: Sampling temperature (lower = more deterministic)
    
    Returns:
        Decoded field value string
    """
    # Apply temperature to logits for more stable predictions
    if temperature > 0:
        value_logits = value_logits / temperature
    
    # Use top-k sampling for better quality (k=5)
    # Get top 5 predictions for each position
    top_k = 5
    top_k_logits, top_k_indices = torch.topk(value_logits, top_k, dim=-1)
    
    # Apply softmax to get probabilities
    probs = F.softmax(top_k_logits, dim=-1)
    
    # Sample from top-k (greedy for now, can use sampling later)
    # For now, use argmax of top-k for stability
    predicted_ids = top_k_indices[:, 0]  # Take top-1 from top-k
    
    # Convert to characters, stopping at <EOS> or <PAD>
    value_chars = []
    eos_token_id = vocab.get('<EOS>', 2)
    
    for token_id in predicted_ids:
        token_id_int = token_id.item()
        
        # Stop at padding or EOS
        if token_id_int == 0:  # Padding token
            break
        if token_id_int == eos_token_id:  # End-of-sequence token
            break
            
        if token_id_int in reverse_vocab:
            char = reverse_vocab[token_id_int]
            if char not in ['<PAD>', '<UNK>', '<EOS>']:
                value_chars.append(char)
    
    decoded = ''.join(value_chars).strip()
    
    # Filter out obviously invalid outputs (too many special chars or too long)
    if len(decoded) > 200:  # Sanity check
        return ""
    
    # Check if output looks like garbage (too many non-alphanumeric chars)
    alnum_ratio = sum(1 for c in decoded if c.isalnum() or c.isspace()) / len(decoded) if decoded else 0
    if len(decoded) > 10 and alnum_ratio < 0.3:  # Less than 30% alphanumeric
        return ""
    
    return decoded


def convert_predictions_to_structured(mapper_instance, predictions: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """
    Convert ML model predictions to structured output format.
    Pure ML approach - no hardcoded extraction.
    """
    result = {
        "patient": {},
        "visit": {},
        "order": {},
        "message": {},
        "lab_results": [],
        "insurance_results": []
    }
    
    # Get reverse vocabulary for decoding
    reverse_vocab = {v: k for k, v in mapper_instance.vocab.items()}
    
    for field_name, value_logits in predictions.items():
        # Decode the predicted value
        value_str = decode_field_value(value_logits[0], mapper_instance.vocab, reverse_vocab)
        
        if not value_str:
            continue
        
        # Map field to structured output
        if field_name.startswith("patient_"):
            field_key = field_name.replace("patient_", "")
            if field_key == "id":
                field_key = "patient_id"
            result["patient"][field_key] = value_str
        elif field_name.startswith("visit_"):
            field_key = field_name.replace("visit_", "")
            result["visit"][field_key] = value_str
        elif field_name.startswith("order_"):
            field_key = field_name.replace("order_", "")
            if field_key == "observation_identifier":
                # Parse code^description format
                if '^' in value_str:
                    parts = value_str.split('^', 1)
                    result["order"][field_key] = {
                        "code": parts[0],
                        "description": parts[1] if len(parts) > 1 else ""
                    }
                else:
                    result["order"][field_key] = {"code": value_str, "description": ""}
            else:
                result["order"][field_key] = value_str
        elif field_name.startswith("message_"):
            field_key = field_name.replace("message_", "")
            result["message"][field_key] = value_str
        elif field_name == "insurance_results":
            try:
                result["insurance_results"] = json.loads(value_str)
            except:
                result["insurance_results"] = []
        elif field_name == "lab_results":
            try:
                result["lab_results"] = json.loads(value_str)
            except:
                result["lab_results"] = []
    
    return result


def predict(mapper_instance, message: str, message_type: str = 'hl7') -> Tuple[Dict[str, Any], float]:
    """
    Make predictions using trained ML model - Pure ML approach.
    No hardcoded extraction logic.
    
    Args:
        mapper_instance: HL7Mapper instance with trained model
        message: HL7 message string
        message_type: Type of message (not used, kept for compatibility)
    
    Returns:
        Tuple of (structured_output_dict, confidence_score)
    """
    if not mapper_instance.is_trained or not mapper_instance.ml_model:
        raise ValueError("Model is not trained or not loaded. Please load a trained model first.")
    
    if not mapper_instance.vocab:
        raise ValueError("Model vocabulary is not loaded. Please load a trained model first.")
    
    try:
        # Parse HL7 message
        from ..parsers import HL7Parser
        parser = HL7Parser()
        parsed_data = parser.parse(message)
        
        # Extract features (consistent with training)
        features = extract_features_for_ml(parsed_data)
        
        # Tokenize input
        input_ids = tokenize_features(features, mapper_instance.vocab, mapper_instance.max_seq_length)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        # Move to device
        device = next(mapper_instance.ml_model.parameters()).device
        input_tensor = input_tensor.to(device)
        
        # Make prediction
        mapper_instance.ml_model.eval()
        with torch.no_grad():
            predictions = mapper_instance.ml_model(input_tensor)
        
        # Check if predictions are valid
        if not predictions or not isinstance(predictions, dict):
            raise ValueError("Model returned invalid predictions")
        
        if len(predictions) == 0:
            raise ValueError("Model returned empty predictions")
        
        # Convert predictions to structured output
        result = convert_predictions_to_structured(mapper_instance, predictions)
        
        # Calculate confidence score (simple: based on non-empty fields)
        from .analyzer import calculate_confidence_score
        confidence = calculate_confidence_score(mapper_instance, result, parsed_data)
        
        return result, confidence
        
    except Exception as e:
        debug_print(f"ML prediction failed: {e}")
        import traceback
        debug_print(traceback.format_exc())
        # Re-raise the exception so it can be handled upstream with proper error messages
        raise
