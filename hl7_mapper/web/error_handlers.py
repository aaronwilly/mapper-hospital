"""
Error handlers for HL7 Mapper web application
"""
import logging

logger = logging.getLogger(__name__)

def register_error_handlers(app):
    """Register error handlers with the Flask app"""
    
    @app.errorhandler(404)
    def not_found_error(error):
        """Handle 404 errors - return simple response"""
        logger.warning(f"404 error: {error}")
        return "Not Found", 404
    
    @app.errorhandler(500)
    def internal_error(error):
        """Handle 500 errors - return simple response"""
        logger.error(f"500 error: {error}")
        return "Internal Server Error", 500
    
    @app.errorhandler(400)
    def bad_request_error(error):
        """Handle 400 errors - return simple response"""
        logger.warning(f"400 error: {error}")
        return "Bad Request", 400
    
    @app.errorhandler(403)
    def forbidden_error(error):
        """Handle 403 errors - return simple response"""
        logger.warning(f"403 error: {error}")
        return "Forbidden", 403

def handle_database_error(error):
    """Handle database-related errors"""
    logger.error(f"Database error: {error}")
    return {
        'error': 'Database operation failed',
        'message': str(error)
    }

def handle_model_error(error):
    """Handle ML model-related errors"""
    logger.error(f"Model error: {error}")
    return {
        'error': 'Model operation failed',
        'message': str(error)
    }
