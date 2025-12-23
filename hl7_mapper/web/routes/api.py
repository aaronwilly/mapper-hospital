"""
API routes blueprint
"""
from flask import Blueprint, jsonify, current_app
from ..error_handlers import handle_database_error, handle_model_error

api_bp = Blueprint('api', __name__)

@api_bp.route('/status')
def status():
    """Get application status"""
    try:
        status = {
            'database_available': current_app.db is not None,
            'model_available': current_app.mapper is not None,
            'model_trained': current_app.mapper.is_trained if current_app.mapper else False,
            'num_predictions': len(current_app.db.get_mapped_records()) if current_app.db else 0
        }
        return jsonify(status)
    except Exception as e:
        error_info = handle_database_error(e)
        return jsonify({'error': error_info['message']}), 500

@api_bp.route('/health')
def health():
    """API health check"""
    return jsonify({
        'status': 'healthy',
        'service': 'HL7 Mapper API',
        'version': '1.0'
    })
