# HL7 Mapper

![Screenshot](Screenshot.png)


An intelligent machine learning system for mapping HL7 messages to database records using BERT-based neural networks. This project provides both a web interface and REST API for training models and making predictions.

## Features

- **BERT-based ML Model**: Uses state-of-the-art BERT transformer for sequence labeling and field mapping
- **Web Interface**: Flask-based web application for easy data upload and model training
- **Bulk Processing**: Upload and process multiple HL7 files simultaneously with database insertion
- **Database Integration**: PostgreSQL support with comprehensive data management and structured tables
- **Quality Gates**: Automatic outlier analysis and data quality validation
- **Flexible Input**: Supports both HL7 and XML message formats
- **Training Pipeline**: Easy-to-use interface for training custom mapping models
- **Prediction System**: Real-time predictions with confidence scores and outlier analysis
- **Structured Data Export**: Convert HL7 messages to structured database records (patient, visit, lab_order, lab_result)
- **Message Parsing**: Built-in parsers for HL7 and XML message formats

## Project Structure

```
HL7Mapper-1/
├── app.py                      # Flask web application entry point
├── hl7_mapper/                 # Core application package
│   ├── __init__.py
│   ├── ml_model.py             # Main ML model interface
│   ├── database.py             # Database management and operations
│   ├── parsers.py              # HL7 and XML message parsers
│   ├── outlier_analyzer.py     # Data quality and outlier analysis
│   ├── normalizer.py           # Data normalization utilities
│   ├── schema.py               # Field mapping schemas
│   ├── data_splitter.py        # Training data splitting utilities
│   ├── ml/                     # Machine learning components
│   │   ├── __init__.py
│   │   ├── bert_models.py      # BERT model and dataset classes
│   │   ├── training.py         # Model training functionality
│   │   ├── predictor.py        # Prediction and inference logic
│   │   ├── extractor.py        # Structured data extraction
│   │   ├── analyzer.py         # Confidence scoring and analysis
│   │   ├── loader.py           # Data loading utilities
│   │   ├── formatters.py       # Data formatting utilities
│   │   └── utils.py            # ML utility functions
│   └── web/                    # Web interface components
│       ├── app_factory.py      # Flask app factory
│       ├── error_handlers.py   # Error handling utilities
│       └── routes/             # Web routes
│           ├── api.py          # REST API endpoints
│           ├── main.py         # Main web routes
│           ├── prediction.py   # Prediction and bulk processing routes
│           └── training.py     # Model training routes
├── templates/                  # HTML templates for web interface
│   ├── base.html
│   ├── index.html
│   ├── data_split.html
│   ├── models.html
│   ├── predict.html           # Single prediction and bulk processing
│   ├── results.html
│   ├── train.html
│   └── training_data.html
├── models/                     # Trained model storage
│   └── [model_name]/          # Individual trained models
│       ├── model.pt            # PyTorch model state
│       ├── tokenizer/          # BERT tokenizer files
│       ├── label_map.json      # Field mapping configuration
│       └── metadata.json       # Model metadata
├── training_data/              # HL7 training files (.hl7)
├── training_outputs/           # Training output files (.json)
├── dataset/                    # Processed training dataset
│   ├── train/                  # Training split
│   ├── valid/                  # Validation split
│   └── test/                   # Test split
├── requirements.txt            # Python dependencies
├── pyproject.toml             # Project configuration
├── database.env               # Database configuration
└── README.md                  # This file
```

## Dependencies

### Open Source Libraries

This project uses the following open source libraries:

#### Core Web Framework
- **Flask** (>=3.1.2) - Lightweight web framework for building the web interface and REST API

#### Machine Learning & Deep Learning
- **torch** (>=2.0.0) - PyTorch deep learning framework for neural network operations
- **transformers** (>=4.30.0) - Hugging Face Transformers library for BERT model integration
- **torchcrf** (>=1.1.0) - Conditional Random Fields layer for PyTorch (sequence labeling)
- **tqdm** (>=4.65.0) - Progress bar library for training visualization
- **seqeval** (>=1.2.2) - Evaluation metrics for sequence labeling tasks

#### Data Processing & Parsing
- **lxml** (>=6.0.2) - XML/HTML parsing library for HL7 message processing
- **pydantic** (>=2.11.9) - Data validation library using Python type annotations

#### Database
- **psycopg2-binary** (>=2.9.9) - PostgreSQL adapter for Python
- **sqlite3** - Built-in Python library for SQLite database (fallback option)

#### Utilities
- **python-dotenv** (>=1.0.0) - Environment variable management from `.env` files

All dependencies are open source and available under their respective licenses (MIT, Apache 2.0, BSD, etc.).

## Installation

### Prerequisites

- Python 3.11 or higher
- pip or uv package manager
- PostgreSQL 12 or higher (optional, SQLite fallback available)
- PostgreSQL server running and accessible (if using PostgreSQL)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd HL7Mapper-1
   ```

2. **Install PostgreSQL** (Optional - SQLite can be used as fallback)
   
   **Ubuntu/Debian:**
   ```bash
   sudo apt update
   sudo apt install postgresql postgresql-contrib
   ```
   
   **macOS (using Homebrew):**
   ```bash
   brew install postgresql
   brew services start postgresql
   ```
   
   **Windows:**
   Download and install from [PostgreSQL official website](https://www.postgresql.org/download/windows/)

3. **Create PostgreSQL database** (Optional)
   ```bash
   # Connect to PostgreSQL as superuser
   sudo -u postgres psql
   
   # Create database and user
   CREATE DATABASE hl7_mapper;
   CREATE USER hl7_user WITH PASSWORD 'your_secure_password';
   GRANT ALL PRIVILEGES ON DATABASE hl7_mapper TO hl7_user;
   \q
   ```

4. **Configure environment variables**
   ```bash
   # Copy the example environment file
   cp env.example database.env
   
   # Edit database.env with your database credentials
   nano database.env
   ```
   
   Update the `database.env` file with your PostgreSQL credentials:
   ```env
   DB_HOST=localhost
   DB_PORT=5432
   DB_NAME=hl7_mapper
   DB_USER=hl7_user
   DB_PASSWORD=your_secure_password
   ```
   
   **Note:** If PostgreSQL is not configured, the application will automatically use SQLite as a fallback.

5. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or using uv (recommended):
   ```bash
   uv pip install -r requirements.txt
   ```
   
   **Note:** PyTorch installation may take several minutes depending on your system. For GPU support, install the appropriate PyTorch version from [pytorch.org](https://pytorch.org/).

6. **Initialize the database**
   The database tables will be created automatically when you first run the application.

## Usage

### Web Interface (Flask)

Start the web application:
```bash
python app.py
```

The web interface will be available at `http://localhost:5000`

**Workflow:**
1. **Upload Training Data**: Go to `/upload` to add HL7/XML messages with their corresponding target database records
2. **View Training Data**: Check `/training-data` to review uploaded samples
3. **Train Model**: Use `/train` to train the BERT-based mapping model
4. **Make Predictions**: Use `/predict` to test the trained model with new messages
5. **Bulk Processing**: Upload multiple HL7 files and insert structured data directly into database tables
6. **Outlier Analysis**: Each prediction includes automatic outlier detection and quality analysis
7. **View Results**: Check `/results` to see prediction history

### Bulk Processing Feature

The system includes a powerful bulk processing feature that allows you to:

1. **Upload Multiple Files**: Select multiple HL7 files (.hl7 or .txt) for batch processing
2. **Model Selection**: Choose which trained model to use for processing
3. **Quality Gates**: Optionally enforce 100% data completeness before database insertion
4. **Database Integration**: Automatically insert structured data into four core tables:
   - `patient` - Demographic information
   - `visit` - Encounter metadata
   - `lab_order` - Lab order details
   - `lab_result` - Lab test results
5. **Progress Tracking**: Real-time progress updates and detailed statistics
6. **Error Handling**: Comprehensive error reporting and duplicate record handling

**Access**: Navigate to `/predict` and scroll down to the "Bulk Insert to Database" section.

### REST API Endpoints

The system provides REST API endpoints for programmatic access:

**Prediction Endpoints:**
- `POST /prediction/predict` - Single message prediction
- `POST /prediction/bulk_insert` - Bulk file processing and database insertion
- `GET /prediction/results` - Retrieve prediction history
- `GET /prediction/models` - List available trained models

**Training Endpoints:**
- `POST /training/train` - Train new model
- `GET /training/data` - Get training data statistics
- `POST /training/split` - Split training data

**Data Management:**
- `GET /api/status` - System status and database information
- `POST /api/export` - Export data to SQL format

## How It Works

### Machine Learning Pipeline

The system uses a BERT-based (Bidirectional Encoder Representations from Transformers) approach for intelligent HL7 field mapping:

1. **Data Preparation**: 
   - HL7 messages are parsed using custom parsers (`parsers.py`)
   - Parsed segments are converted into feature strings for BERT tokenization
   - Training pairs (HL7 message + structured output) are loaded from `training_data/` and `training_outputs/`
   - Data is tokenized using `BertTokenizerFast` from Hugging Face Transformers

2. **Model Architecture**:
   - **Base Model**: `bert-base-cased` from Hugging Face Transformers
   - **Architecture**: BERT encoder with field-specific binary classifiers
   - **Output**: Each target field has its own linear classifier (2 classes: present/absent)
   - **Training**: Uses PyTorch with AdamW optimizer (learning rate: 2e-5)

3. **Model Training**:
   - Training data is split into batches (default batch size: 4)
   - Model is trained for 10 epochs with progress tracking via `tqdm`
   - Each field classifier learns to predict field presence from BERT embeddings
   - Model state, tokenizer, and metadata are saved to `models/` directory

4. **Prediction**:
   - New HL7 messages are parsed and converted to feature strings
   - Features are tokenized and passed through the trained BERT model
   - Model predicts which fields should be present (binary classification)
   - Hardcoded extraction logic extracts actual field values
   - Model predictions guide which extracted fields to include in final output
   - Confidence scores are calculated based on model predictions and data completeness

### Database Schema

The system uses multiple tables for comprehensive data management:

**Core Tables:**
- **mapped_records**: Stores prediction results and confidence scores
- **patient**: Patient demographic information (patient_id, name, dob, gender, address, phone)
- **visit**: Visit/encounter metadata (visit_type, referring_provider, encounter_number, admission_datetime)
- **lab_order**: Lab order details (order_control, order_number, ordering_provider, lab_test_ordered, collection_datetime, etc.)
- **lab_result**: Individual lab test results (test_name, value, units, reference_range, flag, notes)

**Relationships:**
- `patient` → `visit` (1:N) - One patient can have multiple visits
- `visit` → `lab_order` (1:N) - Each visit can include multiple lab orders
- `lab_order` → `lab_result` (1:N) - Each order can have multiple test results

## Configuration

### Model Parameters

The BERT model uses these default settings:
- **BERT Model**: `bert-base-cased` (from Hugging Face Transformers)
- **Max Sequence Length**: 512 tokens (BERT standard)
- **Architecture**: BERT encoder + field-specific binary classifiers
- **Training Epochs**: 10
- **Batch Size**: 4 (configurable in training code)
- **Learning Rate**: 2e-5 (AdamW optimizer)
- **Dropout**: 0.1
- **Device**: Automatically uses CUDA if available, otherwise CPU

### Database

The PostgreSQL database uses the following configuration:

- **Database Type**: PostgreSQL 12+ (with SQLite fallback)
- **Connection**: Configured via environment variables in `database.env` file
- **Tables**: Created automatically on first run with proper foreign key relationships
- **JSON Storage**: Uses PostgreSQL's native JSONB type for efficient JSON operations
- **Connection Pooling**: Uses psycopg2 for reliable database connections
- **Data Integrity**: Enforces referential integrity with foreign key constraints
- **Duplicate Handling**: Gracefully handles duplicate records with ON CONFLICT clauses

## Development

### Adding New Message Types

To support additional message formats:

1. Create a new parser class in `parsers.py`
2. Implement `parse()` and `extract_flat_features()` methods
3. Update the `extract_features_from_message()` function
4. Add the new message type to the web interface

### Extending the Model

The current model architecture can be extended by:

1. Modifying the neural network layers in `ml_model.py`
2. Adding preprocessing steps for different data types
3. Implementing ensemble methods for better accuracy
4. Adding support for multi-label predictions

## Troubleshooting

### Common Issues

1. **Database Connection Issues**
   - Verify PostgreSQL server is running: `sudo systemctl status postgresql`
   - Check database credentials in `database.env` file
   - Ensure database and user exist: `psql -U hl7_user -d hl7_mapper -h localhost`
   - Test connection: `python -c "from hl7_mapper.database import Database; db = Database(); print('Connected successfully')"`

2. **Model Training Fails**
   - Ensure you have at least 2 training samples per target field
   - Check that training data contains valid HL7/XML messages
   - Verify internet connection for BERT model download (first-time download from Hugging Face)
   - Check PyTorch installation: `python -c "import torch; print(torch.__version__)"`
   - Verify transformers library: `python -c "import transformers; print(transformers.__version__)"`
   - Ensure sufficient disk space for model downloads (~500MB for bert-base-cased)
   - Check GPU availability if using CUDA: `python -c "import torch; print(torch.cuda.is_available())"`

3. **Low Prediction Accuracy**
   - Add more diverse training data
   - Ensure training samples cover all expected field values
   - Consider increasing training epochs for complex mappings

4. **Memory Issues**
   - Reduce batch size in `hl7_mapper/ml_model.py`
   - Limit the number of target fields
   - Use smaller BERT model variants

5. **Bulk Processing Issues**
   - Ensure trained models are available before bulk processing
   - Check file format compatibility (.hl7 or .txt files)
   - Verify database permissions for table creation and insertion
   - Monitor disk space for large batch operations

6. **PostgreSQL Specific Issues**
   - Check PostgreSQL logs: `sudo tail -f /var/log/postgresql/postgresql-*.log`
   - Verify JSONB support: `SELECT version();` in psql
   - Ensure sufficient disk space for database growth
   - Check foreign key constraint violations in bulk operations

### Performance Optimization

- **GPU Support**: Install PyTorch with CUDA support for faster training and inference
  - Check GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
  - Install CUDA-enabled PyTorch from [pytorch.org](https://pytorch.org/)
- **Model Caching**: BERT models and tokenizers are cached by Hugging Face Transformers after first download
- **Batch Processing**: Process multiple predictions together for efficiency
- **Database Indexing**: Automatic indexing on frequently queried fields
- **Connection Pooling**: Efficient database connection management via psycopg2
- **Bulk Operations**: Use bulk insert for processing large datasets efficiently
- **Model Optimization**: Trained models can be optimized using PyTorch's quantization or ONNX export

## Acknowledgments

This project is built using the following excellent open source libraries:

- **Flask** - Web framework by Pallets Projects
- **PyTorch** - Deep learning framework by Facebook AI Research
- **Hugging Face Transformers** - State-of-the-art NLP models and utilities
- **lxml** - XML/HTML processing library
- **psycopg2** - PostgreSQL adapter for Python
- **pydantic** - Data validation library

Special thanks to the open source community for making these tools available.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions:
- Create an issue in the repository
- Check the troubleshooting section above
- Review the Flask web interface at `http://localhost:5000` when running the application
- Consult the API documentation available at `http://localhost:5000/api/status` when running

## Changelog

### Recent Updates

- **Bulk Processing**: Added ability to upload and process multiple HL7 files simultaneously
- **Database Integration**: Enhanced with structured tables for patient, visit, lab_order, and lab_result data
- **Quality Gates**: Integrated outlier analysis for data quality validation
- **Progress Tracking**: Real-time progress updates for bulk operations
- **Error Handling**: Comprehensive error reporting and duplicate record management
- **API Enhancement**: Extended REST API with bulk processing endpoints
