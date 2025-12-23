"""
Training functionality for HL7 LSTM model - Pure ML Approach
"""
import os
import json
import glob
from typing import Dict, List
from datetime import datetime

try:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from .hl7_models import HL7AttentionModel, HL7Dataset, build_vocab, TORCH_AVAILABLE
    from .utils import debug_print
    from ..schema import validate_schema
except ImportError:
    TORCH_AVAILABLE = False


def load_hl7_message_pairs() -> List[Dict]:
    """Load HL7 message pairs from training_data and training_outputs folders"""
    pairs = []
    
    # Find all HL7 files in training_data (ORU, RAD, ADT)
    oru_files = glob.glob('training_data/ORU_*.hl7')
    rad_files = glob.glob('training_data/RAD_*.hl7')
    adt_files = glob.glob('training_data/ADT_*.hl7')
    
    all_files = sorted(oru_files) + sorted(rad_files) + sorted(adt_files)
    
    for hl7_file in all_files:
        # Extract file number and type
        filename = os.path.basename(hl7_file)
        if filename.startswith('ORU_'):
            file_num = filename.replace('ORU_', '').replace('.hl7', '')
            json_file = f'training_outputs/ORU_{file_num}.json'
        elif filename.startswith('RAD_'):
            file_num = filename.replace('RAD_', '').replace('.hl7', '')
            json_file = f'training_outputs/RAD_{file_num}.json'
        elif filename.startswith('ADT_'):
            file_num = filename.replace('ADT_', '').replace('.hl7', '')
            json_file = f'training_outputs/ADT_{file_num}.json'
        else:
            continue
        
        if os.path.exists(json_file):
            try:
                # Read HL7 message
                with open(hl7_file, 'r', encoding='utf-8') as f:
                    hl7_message = f.read().strip()
                
                # Read structured output
                with open(json_file, 'r', encoding='utf-8') as f:
                    structured_output = json.load(f)
                
                pairs.append({
                    'hl7_message': hl7_message,
                    'structured_output': structured_output,
                    'file_id': file_num
                })
                
            except Exception as e:
                print(f"Error loading pair {file_num}: {e}")
                continue
    
    return pairs


def train_ml_model(mapper_instance, model_name: str = None) -> bool:
    """Train LSTM model for HL7 field mapping - Pure ML approach"""
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info("=== HL7 LSTM Model Training Started ===")
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Please install torch")
        return False
    
    try:
        logger.info("Step 1: Validating frozen schema...")
        if not validate_schema():
            logger.error("Schema validation failed")
            return False
        logger.info("✓ Schema validation passed")
        
        logger.info("Step 2: Defining output fields...")
        # Define the output fields we want to predict
        output_fields = [
            "patient_patient_id", "patient_name", "patient_dob", "patient_gender", "patient_address", "patient_phone",
            "visit_visit_type", "visit_referring_provider", "visit_admission_datetime", "visit_encounter_number",
            "order_order_control", "order_order_number", "order_ordering_provider", "order_lab_test_ordered",
            "order_collection_datetime", "order_special_note", "order_received_datetime", "order_reported_datetime", 
            "order_observation_identifier", "order_cpt_loinc_code",
            "lab_results", "insurance_results"
        ]
        mapper_instance.output_fields = output_fields
        logger.info(f"✓ Defined {len(output_fields)} output fields")
        
        logger.info("Step 3: Loading HL7 message pairs...")
        training_pairs = load_hl7_message_pairs()
        
        if not training_pairs:
            logger.error("No HL7 message pairs found")
            return False
        
        logger.info(f"✓ Loaded {len(training_pairs)} HL7 message pairs")
        
        logger.info("Step 4: Building vocabulary...")
        vocab = build_vocab(training_pairs)
        mapper_instance.vocab = vocab
        mapper_instance.vocab_size = len(vocab)
        logger.info(f"✓ Built vocabulary with {len(vocab)} tokens")
        
        logger.info("Step 5: Initializing Attention-based model...")
        # Set model parameters
        mapper_instance.max_seq_length = 200
        mapper_instance.max_value_length = 128
        
        # Initialize model with attention mechanism
        mapper_instance.ml_model = HL7AttentionModel(
            num_output_fields=output_fields,
            vocab_size=len(vocab),
            embedding_dim=256,
            hidden_dim=512,
            num_layers=2,
            max_value_length=mapper_instance.max_value_length
        )
        logger.info("✓ Attention-based model initialized")
        
        logger.info("Step 6: Creating datasets...")
        train_dataset = HL7Dataset(
            training_pairs, 
            output_fields, 
            vocab,
            max_seq_length=mapper_instance.max_seq_length,
            max_value_length=mapper_instance.max_value_length
        )
        logger.info(f"✓ Created training dataset with {len(train_dataset)} samples")
        
        logger.info("Step 7: Starting training...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        
        success = _train_ml_model(mapper_instance, train_dataset, None, device, model_name)
        
        if success:
            logger.info("Step 8: Saving model...")
            saved_model_name = save_ml_model(mapper_instance, model_name)
            if saved_model_name:
                logger.info(f"Model saved as: {saved_model_name}")
            mapper_instance.is_trained = True
            logger.info("✅ Attention-based model training completed successfully!")
            return True
        else:
            logger.error("❌ Attention-based model training failed!")
            return False
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def _train_ml_model(mapper_instance, train_dataset, valid_dataset, device, model_name=None):
    """Train the Attention-based model"""
    import logging
    logger = logging.getLogger(__name__)
    
    def custom_collate_fn(batch):
        """Custom collate function to handle field_labels dictionary"""
        input_ids = torch.stack([item['input_ids'] for item in batch])
        
        field_labels = {}
        for field_name in mapper_instance.output_fields:
            field_labels[field_name] = torch.stack([item['field_labels'][field_name] for item in batch])
        
        return {
            'input_ids': input_ids,
            'field_labels': field_labels
        }
    
    try:
        # Move model to device
        mapper_instance.ml_model.to(device)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=custom_collate_fn)
        
        # Setup optimizer with learning rate scheduling
        optimizer = torch.optim.AdamW(mapper_instance.ml_model.parameters(), lr=5e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # Training loop
        mapper_instance.ml_model.train()
        best_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        
        for epoch in range(50):  # More epochs for attention learning
            total_loss = 0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                input_ids = batch["input_ids"].to(device)
                
                # Prepare field labels
                field_labels = {}
                for field_name in mapper_instance.output_fields:
                    field_labels[field_name] = batch["field_labels"][field_name].to(device)
                
                optimizer.zero_grad()
                loss = mapper_instance.ml_model(input_ids, field_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mapper_instance.ml_model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            scheduler.step(avg_loss)
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    logger.info(f"Early stopping at epoch {epoch+1} (no improvement for {max_patience} epochs)")
                    break
        
        logger.info("Training completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def save_ml_model(mapper_instance, model_name: str = None):
    """Save the trained Attention-based model to models folder"""
    try:
        os.makedirs('models', exist_ok=True)
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"hl7_attention_model_{timestamp}"
        
        model_dir = os.path.join('models', model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model state
        model_path = os.path.join(model_dir, 'model.pt')
        torch.save(mapper_instance.ml_model.state_dict(), model_path)
        
        # Save vocabulary
        vocab_path = os.path.join(model_dir, 'vocab.json')
        with open(vocab_path, 'w') as f:
            json.dump(mapper_instance.vocab, f)
        
        # Save output fields
        fields_path = os.path.join(model_dir, 'output_fields.json')
        with open(fields_path, 'w') as f:
            json.dump(mapper_instance.output_fields, f)
        
        # Save model metadata
        metadata = {
            'model_name': model_name,
            'model_type': 'LSTM',  # Keep as LSTM for backward compatibility in UI
            'created_at': datetime.now().isoformat(),
            'num_output_fields': len(mapper_instance.output_fields),
            'output_fields': mapper_instance.output_fields,
            'vocab_size': mapper_instance.vocab_size,
            'max_seq_length': mapper_instance.max_seq_length,
            'max_value_length': mapper_instance.max_value_length,
            'vocab_file': 'vocab.json',
            'model_file': 'model.pt',
            'output_fields_file': 'output_fields.json'
        }
        
        metadata_path = os.path.join(model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Attention-based model saved successfully to {model_dir}")
        return model_name
        
    except Exception as e:
        print(f"Failed to save LSTM model: {e}")
        return None


# Keep backward compatibility
def train_bert_model(mapper_instance, model_name: str = None) -> bool:
    """Backward compatibility wrapper - redirects to train_ml_model"""
    return train_ml_model(mapper_instance, model_name)
