"""
Training routes blueprint
"""
from flask import Blueprint, render_template, request, current_app, jsonify
import json
import os
import logging
import sys
from ..error_handlers import handle_database_error, handle_model_error
from ...parsers import parse_tabular_output
from ...data_splitter import DataSplitter, SplitConfig, SplitResult

training_bp = Blueprint('training', __name__)

@training_bp.route('/data')
def data():
    """View training data"""
    try:
        # Get file-based training data only
        all_files = get_training_files()
        
        # Get filter parameter
        filter_type = request.args.get('filter', 'all')  # 'all', 'ORU', 'ADT', 'RAD'
        
        # Apply filter
        if filter_type == 'ORU':
            file_data = [f for f in all_files if f.get('type') == 'ORU']
        elif filter_type == 'ADT':
            file_data = [f for f in all_files if f.get('type') == 'ADT']
        elif filter_type == 'RAD':
            file_data = [f for f in all_files if f.get('type') == 'RAD']
        else:
            file_data = all_files
        
        # Shuffle for random display
        import random
        random.shuffle(file_data)
        
        # Show only 10 random files
        items_per_page = 10
        random_files = file_data[:items_per_page]
        
        # Count by type
        oru_count = len([f for f in all_files if f.get('type') == 'ORU'])
        adt_count = len([f for f in all_files if f.get('type') == 'ADT'])
        rad_count = len([f for f in all_files if f.get('type') == 'RAD'])
        
        return render_template('training_data.html', 
                             file_data=random_files,
                             total_files=len(all_files),
                             oru_count=oru_count,
                             adt_count=adt_count,
                             rad_count=rad_count,
                             filter_type=filter_type,
                             showing_count=len(random_files),
                             total_filtered=len(file_data))
    except Exception as e:
        error_info = handle_database_error(e)
        return render_template('training_data.html', error=error_info['message'])


def get_training_files():
    """Get list of training files from training_data and training_outputs folders"""
    import os
    import glob
    
    training_dir = 'training_data'
    output_dir = 'training_outputs'
    file_data = []
    
    if not os.path.exists(training_dir):
        return file_data
    
    # Find all ORU_*.hl7 files (Lab reports)
    oru_files = glob.glob(os.path.join(training_dir, 'ORU_*.hl7'))
    
    for input_file in sorted(oru_files):
        # Extract file number
        filename = os.path.basename(input_file)
        file_num = filename.replace('ORU_', '').replace('.hl7', '')
        
        # Check if corresponding JSON output file exists
        output_file = os.path.join(output_dir, f'ORU_{file_num}.json')
        
        if os.path.exists(output_file):
            # Get file sizes
            input_size = os.path.getsize(input_file)
            output_size = os.path.getsize(output_file)
            
            file_data.append({
                'id': f'ORU_{file_num}',
                'type': 'ORU',
                'input_path': input_file.replace('\\', '/'),  # Normalize path separators
                'output_path': output_file.replace('\\', '/'),  # Normalize path separators
                'input_size': input_size,
                'output_size': output_size,
                'input_filename': filename,
                'output_filename': f'ORU_{file_num}.json'
            })
    
    # Find all ADT_*.hl7 files (ADT events)
    adt_files = glob.glob(os.path.join(training_dir, 'ADT_*.hl7'))
    
    for input_file in sorted(adt_files):
        # Extract file number
        filename = os.path.basename(input_file)
        file_num = filename.replace('ADT_', '').replace('.hl7', '')
        
        # Check if corresponding JSON output file exists
        output_file = os.path.join(output_dir, f'ADT_{file_num}.json')
        
        if os.path.exists(output_file):
            # Get file sizes
            input_size = os.path.getsize(input_file)
            output_size = os.path.getsize(output_file)
            
            file_data.append({
                'id': f'ADT_{file_num}',
                'type': 'ADT',
                'input_path': input_file.replace('\\', '/'),  # Normalize path separators
                'output_path': output_file.replace('\\', '/'),  # Normalize path separators
                'input_size': input_size,
                'output_size': output_size,
                'input_filename': filename,
                'output_filename': f'ADT_{file_num}.json'
            })
    
    # Find all RAD_*.hl7 files (Radiology reports)
    rad_files = glob.glob(os.path.join(training_dir, 'RAD_*.hl7'))
    
    for input_file in sorted(rad_files):
        # Extract file number
        filename = os.path.basename(input_file)
        file_num = filename.replace('RAD_', '').replace('.hl7', '')
        
        # Check if corresponding JSON output file exists
        output_file = os.path.join(output_dir, f'RAD_{file_num}.json')
        
        if os.path.exists(output_file):
            # Get file sizes
            input_size = os.path.getsize(input_file)
            output_size = os.path.getsize(output_file)
            
            file_data.append({
                'id': f'RAD_{file_num}',
                'type': 'RAD',
                'input_path': input_file.replace('\\', '/'),  # Normalize path separators
                'output_path': output_file.replace('\\', '/'),  # Normalize path separators
                'input_size': input_size,
                'output_size': output_size,
                'input_filename': filename,
                'output_filename': f'RAD_{file_num}.json'
            })
    
    return file_data

def load_training_data_from_files(training_files):
    """Load training data directly from files for ML training"""
    import os
    import json
    
    training_samples = []
    
    for file_info in training_files:
        try:
            # Read input file (HL7 message)
            with open(file_info['input_path'], 'r', encoding='utf-8') as f:
                hl7_message = f.read().strip()
            
            # Read output file (target records)
            with open(file_info['output_path'], 'r', encoding='utf-8') as f:
                target_records = f.read().strip()
            
            # Parse target records (assuming tabular format)
            # Convert tabular format to structured data for ML training
            parsed_records = parse_tabular_output(target_records)
            
            training_samples.append({
                'hl7_message': hl7_message,
                'target_records': parsed_records,
                'file_id': file_info['id']
            })
            
        except Exception as e:
            print(f"Error loading training file {file_info['id']}: {e}")
            continue
    
    return training_samples

@training_bp.route('/data-split', methods=['GET', 'POST'])
def data_split():
    """Data splitting interface"""
    try:
        if request.method == 'POST':
            # Get split configuration from form
            train_ratio = float(request.form.get('train_ratio', 0.7))
            dev_ratio = float(request.form.get('dev_ratio', 0.15))
            test_ratio = float(request.form.get('test_ratio', 0.15))
            random_seed = int(request.form.get('random_seed', 42))
            ensure_diverse_test = request.form.get('ensure_diverse_test') == 'on'
            min_test_samples = int(request.form.get('min_test_samples', 5))
            
            # Validate ratios
            if abs(train_ratio + dev_ratio + test_ratio - 1.0) > 0.001:
                return render_template('data_split.html', 
                                     error='Split ratios must sum to 1.0',
                                     analysis=None)
            
            # Create split configuration
            config = SplitConfig(
                train_ratio=train_ratio,
                dev_ratio=dev_ratio,
                test_ratio=test_ratio,
                random_seed=random_seed,
                ensure_diverse_test=ensure_diverse_test,
                min_test_samples=min_test_samples
            )
            
            # Create splitter and analyze data
            splitter = DataSplitter(config)
            analysis = splitter.analyze_training_data()
            
            if analysis['total_files'] < 3:
                return render_template('data_split.html',
                                     error='Need at least 3 training files for splitting',
                                     analysis=analysis)
            
            # Perform split
            result = splitter.split_data(analysis)
            
            if result.success:
                return render_template('data_split.html',
                                     success=result.message,
                                     analysis=analysis,
                                     split_result=result)
            else:
                return render_template('data_split.html',
                                     error=result.message,
                                     analysis=analysis)
        
        else:
            # GET request - show current analysis
            splitter = DataSplitter()
            analysis = splitter.analyze_training_data()
            
            return render_template('data_split.html', analysis=analysis)
    
    except Exception as e:
        return render_template('data_split.html',
                             error=f'Error during data splitting: {str(e)}',
                             analysis=None)

@training_bp.route('/api/analyze-data')
def api_analyze_data():
    """API endpoint to analyze training data"""
    try:
        splitter = DataSplitter()
        analysis = splitter.analyze_training_data()
        return jsonify({
            'success': True,
            'analysis': analysis
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@training_bp.route('/api/split-data', methods=['POST'])
def api_split_data():
    """API endpoint to split training data"""
    try:
        data = request.get_json()
        
        # Get split configuration
        train_ratio = float(data.get('train_ratio', 0.7))
        dev_ratio = float(data.get('dev_ratio', 0.15))
        test_ratio = float(data.get('test_ratio', 0.15))
        random_seed = int(data.get('random_seed', 42))
        ensure_diverse_test = data.get('ensure_diverse_test', True)
        min_test_samples = int(data.get('min_test_samples', 5))
        
        # Validate ratios
        if abs(train_ratio + dev_ratio + test_ratio - 1.0) > 0.001:
            return jsonify({
                'success': False,
                'error': 'Split ratios must sum to 1.0'
            })
        
        # Create split configuration
        config = SplitConfig(
            train_ratio=train_ratio,
            dev_ratio=dev_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            ensure_diverse_test=ensure_diverse_test,
            min_test_samples=min_test_samples
        )
        
        # Create splitter and perform split
        splitter = DataSplitter(config)
        analysis = splitter.analyze_training_data()
        
        if analysis['total_files'] < 3:
            return jsonify({
                'success': False,
                'error': 'Need at least 3 training files for splitting'
            })
        
        result = splitter.split_data(analysis)
        
        return jsonify({
            'success': result.success,
            'message': result.message,
            'split_result': {
                'train_files': result.train_files,
                'dev_files': result.dev_files,
                'test_files': result.test_files,
                'split_stats': result.split_stats
            } if result.success else None,
            'error': result.message if not result.success else None
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error during data splitting: {str(e)}'
        })


@training_bp.route('/test-console')
def test_console():
    """Test console output - this should appear immediately"""
    logger = logging.getLogger(__name__)
    
    # Force output to console
    print("\n" + "="*60)
    print("=== CONSOLE TEST - THIS SHOULD APPEAR IMMEDIATELY ===")
    print("="*60)
    print("If you can see this, console output is working!")
    print(f"Timestamp: {__import__('datetime').datetime.now()}")
    print("="*60)
    
    # Also log it
    logger.info("=== CONSOLE TEST - THIS SHOULD APPEAR IMMEDIATELY ===")
    logger.info("If you can see this, console output is working!")
    logger.info(f"Timestamp: {__import__('datetime').datetime.now()}")
    
    # Force flush
    sys.stdout.flush()
    
    return jsonify({
        'status': 'Console test completed',
        'message': 'Check your Flask console NOW - you should see test messages',
        'timestamp': str(__import__('datetime').datetime.now())
    })

@training_bp.route('/preview-file')
def preview_file():
    """Preview a training file"""
    file_path = request.args.get('path', '')
    
    # Debug logging
    print(f"Preview request for path: {file_path}")
    print(f"Current working directory: {os.getcwd()}")
    print(f"File exists: {os.path.exists(file_path)}")
    
    # Security check - ensure file is in training_data or training_outputs directory
    if not (file_path.startswith('training_data/') or file_path.startswith('training_outputs/')):
        return f"Invalid file path: {file_path}", 400
    
    # Check if file exists
    if not os.path.exists(file_path):
        return f"File not found: {file_path}", 404
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Format JSON files for better display
        if file_path.endswith('.json'):
            try:
                json_data = json.loads(content)
                content = json.dumps(json_data, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass  # Return raw content if not valid JSON
        
        return content
    except Exception as e:
        return f"Error reading file: {str(e)}", 500

@training_bp.route('/train', methods=['GET', 'POST'])
def train():
    """Train the model"""
    if current_app.db is None:
        return render_template('train.html', error='Database not available. Please check database connection.')
    
    if current_app.mapper is None:
        return render_template('train.html', error='ML model not available. Please check model initialization.')
    
    if request.method == 'POST':
        try:
            # Train ML model
            model_name = request.form.get('model_name', '').strip()
            if not model_name:
                model_name = None  # Will auto-generate
            
            try:
                logger = logging.getLogger(__name__)
                logger.info(f"Starting ML model training with model name: {model_name}")
                
                success = current_app.mapper.train_bert_model(model_name)
                
                if success:
                    logger.info("ML model training completed successfully!")
                    return render_template('train.html', success=True, model_type='ML')
                else:
                    logger.error("ML model training failed!")
                    return render_template('train.html', error='ML model training failed. Check Flask console logs for details.')
                
            except Exception as e:
                import traceback
                logger = logging.getLogger(__name__)
                
                print(f"\n❌ EXCEPTION DURING ML TRAINING: {str(e)}")
                print(f"Exception type: {type(e).__name__}")
                print("Full traceback:")
                traceback.print_exc()
                sys.stdout.flush()
                
                logger.error(f"Exception during ML training: {str(e)}")
                logger.error(f"Exception type: {type(e).__name__}")
                logger.error("Full traceback:")
                logger.error(traceback.format_exc())
                return render_template('train.html', error=f'ML training failed with exception: {str(e)}. Check Flask console logs for details.')
                
        except Exception as e:
            current_app.logger.error(f"Error during model training: {e}")
            return render_template('train.html', error=f'An unexpected error occurred during training: {e}')
    
    try:
        # Count training files instead of database records
        training_files = get_training_files()
        num_samples = len(training_files)
        
        # Check if ML training is available
        ml_available = hasattr(current_app.mapper, 'train_bert_model')
        
        return render_template('train.html', 
                             num_samples=num_samples,
                             ml_available=ml_available)
    except Exception as e:
        error_info = handle_database_error(e)
        return render_template('train.html', error=error_info['message'])
