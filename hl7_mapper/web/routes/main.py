"""
Main routes blueprint
"""
from flask import Blueprint, render_template, current_app

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@main_bp.route('/health')
def health():
    """Health check endpoint"""
    return {
        'status': 'healthy',
        'database_available': current_app.db is not None,
        'model_available': current_app.mapper is not None
    }

@main_bp.route('/favicon.ico')
def favicon():
    """Handle favicon requests"""
    return '', 204  # No Content
