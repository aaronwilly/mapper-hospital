"""
HL7 Mapper Flask Application
Clean main entry point
"""
import logging
import sys
from hl7_mapper.web.app_factory import create_app

def main():
    """Main entry point for the HL7 Mapper application"""
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    logger = logging.getLogger(__name__)
    
    # Create the application
    app = create_app()
    
    # Log application status
    if app.db is None:
        logger.error("Database not available - some features will be disabled")
    else:
        logger.info("Database connection available")
    
    if app.mapper is None:
        logger.error("ML model not available - some features will be disabled")
    else:
        logger.info("ML model available")
    
    logger.info("Starting HL7 Mapper Flask application...")
    logger.info("Server: http://0.0.0.0:5000")
    logger.info("Web interface: http://localhost:5000")
    logger.info("API endpoints: http://localhost:5000/api/")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
    except Exception as e:
        logger.error(f"Failed to start Flask application: {e}")
        input("Press Enter to exit...")

if __name__ == '__main__':
    main()
