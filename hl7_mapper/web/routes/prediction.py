"""
Prediction routes blueprint
"""
from flask import Blueprint, render_template, request, current_app, jsonify
from ..error_handlers import handle_database_error, handle_model_error
import sys

def debug_print(message):
    """Print debug message to stderr"""
    print(message, file=sys.stderr, flush=True)

prediction_bp = Blueprint('prediction', __name__)

@prediction_bp.route('/predict', methods=['GET', 'POST'])
def predict():
    """Make predictions"""
    if current_app.db is None:
        return render_template('predict.html', error='Database not available. Please check database connection.')
    
    if current_app.mapper is None:
        return render_template('predict.html', error='ML model not available. Please check model initialization.')
    
    # Get available models
    available_models = current_app.mapper.list_available_models()
    
    if request.method == 'POST':
        try:
            message = request.form.get('message', '')
            message_type = request.form.get('message_type', 'hl7')
            selected_model = request.form.get('selected_model', '')
            load_model_only = request.form.get('load_model_only', '')
            
            # Load the selected model if different from current
            if selected_model and selected_model != 'current':
                success = current_app.mapper.load_model(selected_model)
                if not success:
                    return render_template('predict.html', 
                                         error=f'Failed to load model: {selected_model}',
                                         available_models=available_models)
            
            # If this is just a model load request, return success
            if load_model_only:
                return render_template('predict.html', 
                                     success=f'Model {selected_model} loaded successfully!',
                                     available_models=available_models,
                                     selected_model=selected_model)
            
            if not current_app.mapper.is_trained:
                return render_template('predict.html', 
                                     error='No model loaded. Please select a trained model.',
                                     available_models=available_models)
            
            if not message or not message.strip():
                return render_template('predict.html', 
                                     error='Please provide an HL7 message to predict.',
                                     available_models=available_models)
            
            # Detect message type BEFORE prediction (so extraction uses correct type)
            from ...parsers import HL7Parser
            parser = HL7Parser()
            parsed_data = parser.parse(message)
            detected_message_type = current_app.mapper._detect_message_type(parsed_data, raw_message=message)
            
            predictions, confidence = current_app.mapper.predict(message, message_type)
            
            # Check if predictions are empty or invalid
            if not predictions or (isinstance(predictions, dict) and len(predictions) == 0):
                return render_template('predict.html', 
                                     error='Model prediction returned no results. The model may not be properly trained or the input message format may not be recognized.',
                                     message=message,
                                     available_models=available_models,
                                     selected_model=selected_model)
            
            # Check if predictions have actual data (not just empty sections)
            has_data = False
            if isinstance(predictions, dict):
                for section in ['patient', 'visit', 'order', 'message']:
                    if section in predictions and predictions[section] and len(predictions[section]) > 0:
                        has_data = True
                        break
                if not has_data and (predictions.get('lab_results') or predictions.get('insurance_results')):
                    has_data = True
            
            if not has_data:
                return render_template('predict.html', 
                                     error='Model prediction returned empty results. The model may need more training data or the input message may not match the training format.',
                                     message=message,
                                     available_models=available_models,
                                     selected_model=selected_model)
            
            # Perform outlier analysis
            from ...outlier_analyzer import analyze_prediction_outliers
            historical_records = current_app.db.get_mapped_records()[-10:]  # Get last 10 records for comparison
            outlier_analysis = analyze_prediction_outliers(predictions, message, confidence, historical_records, detected_message_type, parsed_data)
            
            current_app.db.save_mapped_record(message, predictions, confidence)
            
            return render_template('predict.html', 
                                 predictions=predictions, 
                                 confidence=confidence,
                                 outlier_analysis=outlier_analysis,
                                 message=message,
                                 message_type=detected_message_type,
                                 available_models=available_models,
                                 selected_model=selected_model)
        except Exception as e:
            error_info = handle_model_error(e)
            debug_print(f"Prediction error: {str(e)}")
            import traceback
            debug_print(traceback.format_exc())
            return render_template('predict.html', 
                                 error=error_info['message'],
                                 message=message if 'message' in locals() else '',
                                 available_models=available_models,
                                 selected_model=selected_model if 'selected_model' in locals() else '')
    
    return render_template('predict.html', available_models=available_models)

@prediction_bp.route('/models')
def models():
    """View and manage trained models"""
    if current_app.mapper is None:
        return render_template('models.html', error='ML model not available. Please check model initialization.')
    
    try:
        available_models = current_app.mapper.list_available_models()
        return render_template('models.html', models=available_models)
    except Exception as e:
        return render_template('models.html', error=f'Error loading models: {str(e)}')

@prediction_bp.route('/results')
def results():
    """View prediction results"""
    if current_app.db is None:
        return render_template('results.html', error='Database not available. Please check database connection.')
    
    try:
        mapped_records = current_app.db.get_mapped_records()
        return render_template('results.html', records=mapped_records)
    except Exception as e:
        error_info = handle_database_error(e)
        return render_template('results.html', error=error_info['message'])

@prediction_bp.route('/bulk_insert', methods=['POST'])
def bulk_insert():
    """Process multiple HL7 files and insert structured data into database"""
    if current_app.db is None:
        return jsonify({'success': False, 'error': 'Database not available'})
    
    if current_app.mapper is None:
        return jsonify({'success': False, 'error': 'ML model not available'})
    
    try:
        # Get form data
        bulk_model = request.form.get('bulk_model', '')
        quality_check = request.form.get('quality_check') == 'on'
        files = request.files.getlist('hl7_files')
        
        if not bulk_model:
            return jsonify({'success': False, 'error': 'No model selected'})
        
        if not files or len(files) == 0:
            return jsonify({'success': False, 'error': 'No files uploaded'})
        
        # Load the selected model
        success = current_app.mapper.load_model(bulk_model)
        if not success:
            return jsonify({'success': False, 'error': f'Failed to load model: {bulk_model}'})
        
        if not current_app.mapper.is_trained:
            return jsonify({'success': False, 'error': 'Model not trained'})
        
        # Process files
        processed_files = 0
        inserted_records = 0
        skipped_files = 0
        error_files = 0
        errors = []
        
        for i, file in enumerate(files):
            try:
                # Read file content
                content = file.read().decode('utf-8')
                if not content.strip():
                    skipped_files += 1
                    continue
                
                # Make prediction
                predictions, confidence = current_app.mapper.predict(content, 'hl7')
                
                # Check quality if required
                if quality_check:
                    from ...outlier_analyzer import OutlierAnalyzer
                    from ...parsers import HL7Parser
                    parser = HL7Parser()
                    parsed_data = parser.parse(content)
                    analyzer = OutlierAnalyzer()
                    analysis = analyzer.analyze_prediction(predictions, content, confidence, None, None, parsed_data)
                    
                    # Check if all sections have 100% completeness
                    all_complete = True
                    for section, data in analysis["field_analysis"]["completeness"].items():
                        if data["completeness_score"] < 1.0:
                            all_complete = False
                            break
                    
                    if not all_complete:
                        skipped_files += 1
                        continue
                
                # Insert structured data into database
                record_counts = current_app.db.insert_structured_data(predictions)
                
                # Count total inserted records
                total_inserted = sum(record_counts.values())
                if total_inserted > 0:
                    inserted_records += total_inserted
                    processed_files += 1
                else:
                    skipped_files += 1
                
            except Exception as e:
                error_files += 1
                errors.append(f"File {file.filename}: {str(e)}")
                debug_print(f"Error processing file {file.filename}: {str(e)}")
        
        # Save summary to mapped_records
        summary_message = f"Bulk processed {len(files)} files using model {bulk_model}"
        summary_predictions = {
            'summary': {
                'total_files': len(files),
                'processed_files': processed_files,
                'inserted_records': inserted_records,
                'skipped_files': skipped_files,
                'error_files': error_files,
                'quality_check_enabled': quality_check
            }
        }
        current_app.db.save_mapped_record(summary_message, summary_predictions, 1.0)
        
        return jsonify({
            'success': True,
            'processed_files': processed_files,
            'inserted_records': inserted_records,
            'skipped_files': skipped_files,
            'error_files': error_files,
            'errors': errors[:5]  # Limit to first 5 errors
        })
        
    except Exception as e:
        debug_print(f"Bulk insert error: {str(e)}")
        return jsonify({'success': False, 'error': f'Bulk processing failed: {str(e)}'})

