"""
Script to train the HL7 ML model
Run this script to retrain the model with the new architecture

Usage:
    python train_model.py [model_name]
    
Example:
    python train_model.py my_hl7_model_v2
"""
import sys
import logging
from hl7_mapper.ml_model import HL7Mapper

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)

def main():
    """Train the HL7 ML model"""
    logger.info("=" * 60)
    logger.info("HL7 ML Model Training Script")
    logger.info("=" * 60)
    
    # Create mapper instance
    mapper = HL7Mapper()
    
    # Get model name from command line or use None for auto-generated
    if len(sys.argv) > 1:
        model_name = sys.argv[1].strip()
        if not model_name:
            model_name = None
    else:
        model_name = None
    
    logger.info(f"Starting training with model name: {model_name or 'auto-generated'}")
    logger.info("This may take a while depending on your training data size...")
    print()
    
    try:
        # Train the model
        success = mapper.train_bert_model(model_name)
        
        if success:
            logger.info("=" * 60)
            logger.info("[SUCCESS] Training completed successfully!")
            logger.info("=" * 60)
            logger.info(f"Model saved. You can now use it for predictions.")
            return 0
        else:
            logger.error("=" * 60)
            logger.error("[FAILED] Training failed!")
            logger.error("=" * 60)
            logger.error("Check the logs above for error details.")
            return 1
            
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user.")
        return 1
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        return 1

if __name__ == '__main__':
    sys.exit(main())

