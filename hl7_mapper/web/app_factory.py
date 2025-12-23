"""
Application factory for HL7 Mapper web application
"""
from flask import Flask
import logging
import os
from ..database import Database
from ..ml_model import HL7Mapper

def create_app():
    """Create and configure the Flask application"""
    
    # Get logger (logging should already be configured by main)
    logger = logging.getLogger(__name__)
    
    # Get the project root directory (two levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    templates_path = os.path.join(project_root, 'templates')
    
    app = Flask(__name__, template_folder=templates_path)
    app.config['SECRET_KEY'] = 'dev-secret-key'
    
    # Initialize database and model with error handling
    db = None
    mapper = None
    
    try:
        logger.info("Initializing database connection...")
        db = Database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    try:
        logger.info("Initializing ML model...")
        mapper = HL7Mapper()
        logger.info("ML model initialized successfully")
        
        # Try to load existing model (only log if successful)
        try:
            mapper.load_model()
            logger.info("Existing model loaded successfully")
        except Exception as e:
            logger.debug(f"Could not load existing model: {e}")
            logger.info("Will train new model when data is available")
    except Exception as e:
        logger.error(f"Failed to initialize ML model: {e}")
    
    # Store in app context
    app.db = db
    app.mapper = mapper
    app.logger = logger
    
    # Register blueprints
    from .routes.main import main_bp
    from .routes.training import training_bp
    from .routes.prediction import prediction_bp
    from .routes.api import api_bp
    
    app.register_blueprint(main_bp)
    app.register_blueprint(training_bp, url_prefix='/training')
    app.register_blueprint(prediction_bp, url_prefix='/prediction')
    app.register_blueprint(api_bp, url_prefix='/api')
    
    # Register error handlers
    from .error_handlers import register_error_handlers
    register_error_handlers(app)
    
    return app
