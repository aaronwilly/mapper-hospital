"""
Attention-based Model for HL7 Field Mapping - Pure ML Approach
Uses attention mechanism to extract field values from structured HL7 data
"""
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from typing import Dict, List, Any, Tuple

try:
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Install torch for ML training.", file=sys.stderr)


class HL7AttentionModel(nn.Module):
    """
    Attention-based model for HL7 field value extraction.
    Uses attention to find and extract relevant values from input features.
    """
    def __init__(self, num_output_fields: List[str], vocab_size: int = 1000, embedding_dim: int = 256, 
                 hidden_dim: int = 512, num_layers: int = 2, max_value_length: int = 128):
        super().__init__()
        self.num_output_fields = num_output_fields
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_value_length = max_value_length
        
        # Input embedding with proper initialization
        self.input_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        nn.init.normal_(self.input_embedding.weight, mean=0.0, std=0.02)
        self.input_embedding.weight.data[0].fill_(0)  # Keep padding at 0
        
        # Encoder: LSTM to encode input sequence
        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Initialize LSTM weights
        for name, param in self.encoder.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                # Set forget gate bias to 1
                n = param.size(0)
                start, end = n // 4, n // 2
                param.data[start:end].fill_(1)
        
        # Field-specific attention and extraction heads with copy mechanism
        self.field_heads = nn.ModuleDict()
        for field_name in num_output_fields:
            # Attention mechanism for this field
            self.field_heads[field_name] = nn.ModuleDict({
                'attention': nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=8,
                    batch_first=True
                ),
                'query': nn.Linear(hidden_dim, hidden_dim),
                # Copy mechanism: learn to copy from input or generate
                'copy_gate': nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                    nn.Sigmoid()  # Probability of copying vs generating
                ),
                'value_extractor': nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim, max_value_length * vocab_size)
                ),
                # Pointer network for copying from input
                'pointer': nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1)
                )
            })
    
    def forward(self, input_ids: torch.Tensor, field_labels: Dict[str, torch.Tensor] = None):
        """
        Forward pass with attention-based field extraction.
        
        Args:
            input_ids: [batch_size, seq_length] - tokenized HL7 features
            field_labels: Dict of [batch_size, max_value_length] - target values
        
        Returns:
            If training: loss tensor
            If inference: Dict of [batch_size, max_value_length, vocab_size] predictions
        """
        batch_size = input_ids.size(0)
        
        # Embed input
        embedded = self.input_embedding(input_ids)  # [batch_size, seq_length, embedding_dim]
        
        # Encode with LSTM
        encoded, _ = self.encoder(embedded)  # [batch_size, seq_length, hidden_dim]
        
        field_predictions = {}
        losses = []
        
        for field_name, head in self.field_heads.items():
            # Create query for this field (learned field-specific query)
            query = self.field_heads[field_name]['query'](encoded.mean(dim=1, keepdim=True))  # [batch_size, 1, hidden_dim]
            
            # Apply attention: find relevant parts of input for this field
            attn_output, attn_weights = self.field_heads[field_name]['attention'](
                query, encoded, encoded
            )  # [batch_size, 1, hidden_dim]
            
            # Get attended context
            context = attn_output.squeeze(1)  # [batch_size, hidden_dim]
            
            # Generate value logits for all positions at once
            value_logits_flat = self.field_heads[field_name]['value_extractor'](context)
            value_logits = value_logits_flat.view(batch_size, self.max_value_length, self.vocab_size)
            
            # Copy mechanism: compute pointer scores over input sequence
            # This allows model to learn to copy values directly from input
            pointer_scores = self.field_heads[field_name]['pointer'](encoded)  # [batch_size, seq_length, 1]
            pointer_scores = pointer_scores.squeeze(-1)  # [batch_size, seq_length]
            pointer_probs = F.softmax(pointer_scores, dim=-1)  # [batch_size, seq_length]
            
            # Copy gate: decide whether to copy or generate
            copy_gate = self.field_heads[field_name]['copy_gate'](context)  # [batch_size, 1]
            copy_prob = copy_gate.squeeze(-1)  # [batch_size]
            
            # Combine generation and copy: enhance logits with copy mechanism
            # For each position, add probability mass from input tokens that can be copied
            combined_logits = value_logits.clone()
            
            # Enhance copy: add probability mass from input tokens
            # This allows the model to learn to copy values from the input sequence
            for batch_idx in range(batch_size):
                # For each input token, add its probability to corresponding vocab position
                for seq_idx in range(input_ids.size(1)):
                    input_token = input_ids[batch_idx, seq_idx].item()
                    if input_token > 0 and input_token < self.vocab_size:
                        copy_weight = pointer_probs[batch_idx, seq_idx] * copy_prob[batch_idx]
                        # Distribute copy weight across all positions
                        for pos in range(self.max_value_length):
                            combined_logits[batch_idx, pos, input_token] += copy_weight
            
            field_predictions[field_name] = combined_logits
            
            # Calculate loss if labels provided
            if field_labels is not None and field_name in field_labels:
                labels = field_labels[field_name]  # [batch_size, max_value_length]
                loss_fn = nn.CrossEntropyLoss(ignore_index=0)
                loss = loss_fn(combined_logits.view(-1, self.vocab_size), labels.view(-1))
                losses.append(loss)
        
        if field_labels is not None:
            if losses:
                total_loss = torch.stack(losses).mean()
                return total_loss
            else:
                return torch.tensor(0.0, requires_grad=True)
        else:
            return field_predictions


class HL7Dataset(Dataset):
    """
    Dataset class for HL7 training with consistent feature generation.
    """
    def __init__(self, message_pairs: List[Dict], output_fields: List[str], 
                 vocab: Dict[str, int], max_seq_length: int = 200, max_value_length: int = 128):
        self.message_pairs = message_pairs
        self.output_fields = output_fields
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.max_seq_length = max_seq_length
        self.max_value_length = max_value_length
        self.processed_data = []
        
        for pair in message_pairs:
            processed = self._preprocess_sample(pair)
            if processed:
                self.processed_data.append(processed)
    
    def _preprocess_sample(self, pair: Dict) -> Dict:
        """Preprocess a single HL7 message pair"""
        hl7_message = pair["hl7_message"]
        structured_output = pair["structured_output"]
        
        # Parse HL7 message
        from ..parsers import HL7Parser
        parser = HL7Parser()
        parsed_data = parser.parse(hl7_message)
        
        # Generate consistent features
        features = self._extract_features(parsed_data)
        
        # Tokenize features
        input_ids = self._tokenize_features(features)
        
        # Create field value labels
        field_labels = {}
        for field_name in self.output_fields:
            field_value = self._get_field_value(structured_output, field_name)
            if field_value and str(field_value).strip():
                value_str = str(field_value).strip()
                value_tokens = self._tokenize_value(value_str)
                field_labels[field_name] = torch.tensor(value_tokens, dtype=torch.long)
            else:
                field_labels[field_name] = torch.zeros(self.max_value_length, dtype=torch.long)
        
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "field_labels": field_labels,
            "structured_output": structured_output
        }
    
    def _extract_features(self, parsed_data: Dict[str, Any]) -> List[str]:
        """Extract features from parsed HL7 data - consistent with inference"""
        features = []
        
        for segment_name, segments in parsed_data.items():
            if not segments:
                continue
            
            segment = segments[0]
            for field_name, field_value in segment.items():
                if field_value and str(field_value).strip():
                    if isinstance(field_value, list):
                        value_str = '^'.join(str(v) for v in field_value if v)
                    else:
                        value_str = str(field_value)
                    features.append(f"{segment_name}_{field_name}={value_str}")
        
        return features
    
    def _tokenize_features(self, features: List[str]) -> List[int]:
        """Tokenize feature list into token IDs"""
        feature_str = " ".join(features)
        
        tokens = []
        for char in feature_str[:self.max_seq_length]:
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                tokens.append(self.vocab.get('<UNK>', 1))
        
        if len(tokens) < self.max_seq_length:
            tokens.extend([0] * (self.max_seq_length - len(tokens)))
        else:
            tokens = tokens[:self.max_seq_length]
        
        return tokens
    
    def _tokenize_value(self, value: str) -> List[int]:
        """Tokenize a field value into token IDs, appending <EOS> token"""
        tokens = []
        eos_token = self.vocab.get('<EOS>', 2)
        
        # Tokenize the value (leave room for EOS)
        max_value_chars = self.max_value_length - 1
        for char in value[:max_value_chars]:
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                tokens.append(self.vocab.get('<UNK>', 1))
        
        # Add EOS token
        tokens.append(eos_token)
        
        # Pad to max_value_length
        if len(tokens) < self.max_value_length:
            tokens.extend([0] * (self.max_value_length - len(tokens)))
        else:
            tokens = tokens[:self.max_value_length]
        
        return tokens
    
    def _get_field_value(self, structured_output: Dict, field_name: str) -> Any:
        """Get the value of a specific field from the structured output"""
        if field_name.startswith("patient_"):
            field_key = field_name.replace("patient_", "")
            if field_key == "id":
                field_key = "patient_id"
            return structured_output.get("patient", {}).get(field_key, "")
        elif field_name.startswith("visit_"):
            field_key = field_name.replace("visit_", "")
            return structured_output.get("visit", {}).get(field_key, "")
        elif field_name.startswith("order_"):
            field_key = field_name.replace("order_", "")
            order_data = structured_output.get("order", {})
            if field_key == "observation_identifier":
                obs_id = order_data.get("observation_identifier", {})
                if isinstance(obs_id, dict) and obs_id:
                    code = obs_id.get("code", "")
                    desc = obs_id.get("description", "")
                    return f"{code}^{desc}" if code else ""
                return ""
            return order_data.get(field_key, "")
        elif field_name.startswith("message_"):
            field_key = field_name.replace("message_", "")
            return structured_output.get("message", {}).get(field_key, "")
        elif field_name == "insurance_results":
            insurance_results = structured_output.get("insurance_results", [])
            if isinstance(insurance_results, list) and len(insurance_results) > 0:
                return json.dumps(insurance_results)
            return ""
        elif field_name == "lab_results":
            lab_results = structured_output.get("lab_results", [])
            if isinstance(lab_results, list) and len(lab_results) > 0:
                return json.dumps(lab_results)
            return ""
        else:
            return structured_output.get(field_name, "")
    
    def __len__(self):
        return len(self.processed_data)
    
    def __getitem__(self, idx):
        return self.processed_data[idx]


def build_vocab(message_pairs: List[Dict]) -> Dict[str, int]:
    """Build vocabulary from training data"""
    vocab = {'<PAD>': 0, '<UNK>': 1, '<EOS>': 2}  # Add End-of-Sequence token
    char_set = set()
    
    for pair in message_pairs:
        # From HL7 message
        for char in pair["hl7_message"]:
            char_set.add(char)
        
        # From structured output
        structured_output = pair["structured_output"]
        for field_name in ["patient", "visit", "order", "message"]:
            section = structured_output.get(field_name, {})
            if isinstance(section, dict):
                for value in section.values():
                    if value:
                        for char in str(value):
                            char_set.add(char)
        
        # From arrays
        for array_name in ["lab_results", "insurance_results"]:
            array_data = structured_output.get(array_name, [])
            if isinstance(array_data, list):
                for item in array_data:
                    for char in json.dumps(item):
                        char_set.add(char)
    
    # Add common HL7 delimiters and special tokens
    special_chars = ['|', '^', '~', '&', '\\', '\r', '\n', '=', '_', ' ']
    for char in special_chars:
        char_set.add(char)
    
    # Build vocab (start from 3 since we have <PAD>=0, <UNK>=1, <EOS>=2)
    for idx, char in enumerate(sorted(char_set), start=3):
        vocab[char] = idx
    
    return vocab


if not TORCH_AVAILABLE:
    class HL7AttentionModel:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch not available")
    
    class HL7Dataset:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch not available")
