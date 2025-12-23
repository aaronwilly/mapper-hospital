"""
Database layer for HL7 Mapper
Enhanced with structured data tables and quality gates
"""
import psycopg2
import psycopg2.extras
import sqlite3
import json
import os
import logging
from typing import List, Dict, Any, Tuple, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Database:
    def __init__(self, use_sqlite_fallback: bool = True):
        # PostgreSQL configuration
        self.db_config = {
            'host': os.getenv('DB_HOST', '127.0.0.1'),
            'port': os.getenv('DB_PORT', '5432'),
            'database': os.getenv('DB_NAME', 'postgres'),
            'user': os.getenv('DB_USER', 'postgres'),
            'password': os.getenv('DB_PASSWORD', 'admin')
        }
        
        self.use_sqlite_fallback = use_sqlite_fallback
        self.sqlite_path = os.getenv('SQLITE_PATH', 'hl7_data.db')
        self.postgres_available = False
        
        logger.info(f"Using database config: {self.db_config['host']}:{self.db_config['port']}/{self.db_config['database']}")
        
        # Try to initialize PostgreSQL, fallback to SQLite if needed
        try:
            self.init_postgres_db()
            self.postgres_available = True
            logger.info("PostgreSQL database initialized successfully")
        except Exception as e:
            logger.warning(f"PostgreSQL initialization failed: {e}")
            if self.use_sqlite_fallback:
                logger.info("Falling back to SQLite database")
                self.init_sqlite_db()
            else:
                raise
    
    def get_connection(self):
        """Get database connection (PostgreSQL or SQLite)"""
        if self.postgres_available:
            return self.get_postgres_connection()
        else:
            return self.get_sqlite_connection()
    
    def get_postgres_connection(self):
        try:
            logger.info(f"Attempting to connect to PostgreSQL database: {self.db_config['database']} on {self.db_config['host']}:{self.db_config['port']}")
            
            # Add connection parameters to handle Windows IPv6 issues
            conn_params = self.db_config.copy()
            conn_params['connect_timeout'] = int(os.getenv('DB_CONNECT_TIMEOUT', '10'))
            
            # Force IPv4 connection on Windows
            import platform
            if platform.system() == 'Windows':
                conn_params['host'] = '127.0.0.1'
                logger.info("Windows detected - forcing IPv4 connection")
            
            conn = psycopg2.connect(**conn_params)
            logger.info("Successfully connected to PostgreSQL database")
            return conn
        except psycopg2.Error as e:
            logger.error(f"Failed to connect to PostgreSQL database: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error connecting to database: {e}")
            raise
    
    def get_sqlite_connection(self):
        try:
            conn = sqlite3.connect(self.sqlite_path)
            conn.row_factory = sqlite3.Row
            logger.info(f"Connected to SQLite database: {self.sqlite_path}")
            return conn
        except Exception as e:
            logger.error(f"Failed to connect to SQLite database: {e}")
            raise
    
    def init_postgres_db(self):
        """Initialize PostgreSQL database with all required tables"""
        try:
            logger.info("Initializing PostgreSQL database tables...")
            conn = self.get_postgres_connection()
            cursor = conn.cursor()
            
            # Create mapped_records table (existing)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mapped_records (
                    id SERIAL PRIMARY KEY,
                    hl7_message TEXT NOT NULL,
                    predicted_records JSONB NOT NULL,
                    confidence_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            logger.info("Created/verified mapped_records table")
            
            # Create structured data tables
            self._create_structured_tables_postgres(cursor)
            
            conn.commit()
            conn.close()
            logger.info("PostgreSQL database initialization completed successfully")
            
        except psycopg2.Error as e:
            logger.error(f"PostgreSQL database initialization failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during PostgreSQL database initialization: {e}")
            raise
    
    def init_sqlite_db(self):
        """Initialize SQLite database with all required tables"""
        try:
            logger.info("Initializing SQLite database tables...")
            conn = self.get_sqlite_connection()
            cursor = conn.cursor()
            
            # Create mapped_records table (existing)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mapped_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hl7_message TEXT NOT NULL,
                    predicted_records TEXT NOT NULL,
                    confidence_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            logger.info("Created/verified mapped_records table")
            
            # Create structured data tables
            self._create_structured_tables_sqlite(cursor)
            
            conn.commit()
            conn.close()
            logger.info("SQLite database initialization completed successfully")
            
        except Exception as e:
            logger.error(f"SQLite database initialization failed: {e}")
            raise
    
    def _create_structured_tables_postgres(self, cursor):
        """Create structured data tables for PostgreSQL"""
        # Patient table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patient (
                id SERIAL PRIMARY KEY,
                patient_id VARCHAR(50) UNIQUE NOT NULL,
                name VARCHAR(100),
                first_name VARCHAR(50),
                last_name VARCHAR(50),
                dob DATE,
                gender VARCHAR(10),
                address TEXT,
                phone VARCHAR(25),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Visit table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS visit (
                id SERIAL PRIMARY KEY,
                visit_type VARCHAR(50),
                referring_provider VARCHAR(100),
                encounter_number VARCHAR(50),
                admission_datetime TIMESTAMP,
                patient_id INTEGER REFERENCES patient(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Lab order table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lab_order (
                id SERIAL PRIMARY KEY,
                order_control VARCHAR(50),
                order_number VARCHAR(50),
                ordering_provider VARCHAR(100),
                lab_test_ordered VARCHAR(150),
                collection_datetime TIMESTAMP,
                received_datetime TIMESTAMP,
                reported_datetime TIMESTAMP,
                special_note TEXT,
                cpt_loinc_code VARCHAR(50),
                visit_id INTEGER REFERENCES visit(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Lab result table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lab_result (
                id SERIAL PRIMARY KEY,
                test_name VARCHAR(150),
                value NUMERIC,
                units VARCHAR(50),
                reference_range VARCHAR(50),
                flag VARCHAR(5),
                notes TEXT,
                order_id INTEGER REFERENCES lab_order(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        logger.info("Created structured data tables for PostgreSQL")
    
    def _create_structured_tables_sqlite(self, cursor):
        """Create structured data tables for SQLite"""
        # Patient table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patient (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id VARCHAR(50) UNIQUE NOT NULL,
                name VARCHAR(100),
                first_name VARCHAR(50),
                last_name VARCHAR(50),
                dob DATE,
                gender VARCHAR(10),
                address TEXT,
                phone VARCHAR(25),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Visit table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS visit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                visit_type VARCHAR(50),
                referring_provider VARCHAR(100),
                encounter_number VARCHAR(50),
                admission_datetime TIMESTAMP,
                patient_id INTEGER REFERENCES patient(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Lab order table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lab_order (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_control VARCHAR(50),
                order_number VARCHAR(50),
                ordering_provider VARCHAR(100),
                lab_test_ordered VARCHAR(150),
                collection_datetime TIMESTAMP,
                received_datetime TIMESTAMP,
                reported_datetime TIMESTAMP,
                special_note TEXT,
                cpt_loinc_code VARCHAR(50),
                visit_id INTEGER REFERENCES visit(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Lab result table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lab_result (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_name VARCHAR(150),
                value NUMERIC,
                units VARCHAR(50),
                reference_range VARCHAR(50),
                flag VARCHAR(5),
                notes TEXT,
                order_id INTEGER REFERENCES lab_order(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        logger.info("Created structured data tables for SQLite")
    
    def init_db(self):
        """Initialize database (wrapper for backward compatibility)"""
        if self.postgres_available:
            self.init_postgres_db()
        else:
            self.init_sqlite_db()
    
    def save_mapped_record(self, hl7_message: str, predicted_records: Dict, confidence: float = 0.0):
        """Save mapped record (existing functionality)"""
        try:
            logger.info(f"Saving mapped record with confidence score: {confidence}")
            conn = self.get_connection()
            cursor = conn.cursor()
            
            if self.postgres_available:
                cursor.execute('''
                    INSERT INTO mapped_records (hl7_message, predicted_records, confidence_score)
                    VALUES (%s, %s, %s)
                ''', (hl7_message, json.dumps(predicted_records), confidence))
            else:
                cursor.execute('''
                    INSERT INTO mapped_records (hl7_message, predicted_records, confidence_score)
                    VALUES (?, ?, ?)
                ''', (hl7_message, json.dumps(predicted_records), confidence))
            
            conn.commit()
            conn.close()
            logger.info("Mapped record saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save mapped record: {e}")
            raise
    
    def get_mapped_records(self) -> List[Dict]:
        """Get mapped records (existing functionality)"""
        try:
            logger.info("Retrieving mapped records from database...")
            conn = self.get_connection()
            
            if self.postgres_available:
                cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
                cursor.execute('SELECT id, hl7_message, predicted_records, confidence_score, created_at FROM mapped_records ORDER BY created_at DESC LIMIT 50')
                rows = cursor.fetchall()
                
                data = []
                for row in rows:
                    data.append({
                        'id': row['id'],
                        'hl7_message': row['hl7_message'],
                        'predicted_records': row['predicted_records'],  # PostgreSQL JSONB is already parsed
                        'confidence_score': row['confidence_score'],
                        'created_at': row['created_at']
                    })
            else:
                cursor = conn.cursor()
                cursor.execute('SELECT id, hl7_message, predicted_records, confidence_score, created_at FROM mapped_records ORDER BY created_at DESC LIMIT 50')
                rows = cursor.fetchall()
                
                data = []
                for row in rows:
                    data.append({
                        'id': row[0],
                        'hl7_message': row[1],
                        'predicted_records': json.loads(row[2]),  # SQLite stores as TEXT
                        'confidence_score': row[3],
                        'created_at': row[4]
                    })
            
            conn.close()
            logger.info(f"Retrieved {len(data)} mapped records")
            return data
            
        except Exception as e:
            logger.error(f"Failed to retrieve mapped records: {e}")
            raise
    
    def check_data_quality_for_database(self, structured_data: Dict[str, Any], 
                                       original_message: str, 
                                       confidence: float = 0.7) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if data quality is sufficient for database storage (100% completeness)
        """
        try:
            # Import outlier analyzer
            from .outlier_analyzer import analyze_prediction_outliers
            
            # Run outlier analysis
            analysis = analyze_prediction_outliers(structured_data, original_message, confidence)
            
            # Check completeness scores
            completeness = analysis.get("field_analysis", {}).get("completeness", {})
            
            # Define required sections and their minimum completeness thresholds
            required_sections = {
                "patient": 1.0,    # 100% required
                "visit": 1.0,       # 100% required  
                "order": 1.0,       # 100% required
                "lab_results": 1.0  # 100% required
            }
            
            is_ready = True
            missing_sections = []
            
            for section, required_score in required_sections.items():
                section_completeness = completeness.get(section, {})
                actual_score = section_completeness.get("completeness_score", 0.0)
                
                if actual_score < required_score:
                    is_ready = False
                    missing_sections.append({
                        "section": section,
                        "required": required_score,
                        "actual": actual_score,
                        "missing_fields": section_completeness.get("quality_issues", [])
                    })
            
            # Check for any data quality issues
            quality_issues = analysis.get("field_analysis", {}).get("quality", {})
            malformed_fields = quality_issues.get("malformed_fields", [])
            
            if malformed_fields:
                is_ready = False
                missing_sections.append({
                    "section": "data_quality",
                    "issue": "malformed_fields",
                    "fields": malformed_fields
                })
            
            return is_ready, {
                "is_ready_for_database": is_ready,
                "completeness_scores": completeness,
                "missing_sections": missing_sections,
                "quality_issues": quality_issues,
                "analysis": analysis
            }
            
        except Exception as e:
            logger.error(f"Data quality check failed: {e}")
            return False, {"error": str(e)}
    
    def insert_structured_data(self, structured_data: Dict[str, Any]) -> Dict[str, int]:
        """Insert structured HL7 data into database and return record counts"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            record_counts = {'patient': 0, 'visit': 0, 'lab_order': 0, 'lab_result': 0}
            
            # Extract data sections
            patient_data = structured_data.get("patient", {})
            visit_data = structured_data.get("visit", {})
            order_data = structured_data.get("order", {})
            lab_results = structured_data.get("lab_results", [])
            
            # Insert patient
            patient_id = self._insert_patient(cursor, patient_data)
            if not patient_id:
                return record_counts
            record_counts['patient'] = 1
            
            # Insert visit
            visit_id = self._insert_visit(cursor, visit_data, patient_id)
            if not visit_id:
                return record_counts
            record_counts['visit'] = 1
            
            # Insert lab order
            order_id = self._insert_lab_order(cursor, order_data, visit_id)
            if not order_id:
                return record_counts
            record_counts['lab_order'] = 1
            
            # Insert lab results
            for lab_result in lab_results:
                if self._insert_lab_result(cursor, lab_result, order_id):
                    record_counts['lab_result'] += 1
            
            conn.commit()
            conn.close()
            logger.info("Structured data inserted successfully")
            return record_counts
            
        except Exception as e:
            logger.error(f"Structured data insertion failed: {e}")
            return {'patient': 0, 'visit': 0, 'lab_order': 0, 'lab_result': 0}
    
    def _insert_patient(self, cursor, patient_data: Dict[str, Any]) -> Optional[int]:
        """Insert patient data and return patient ID"""
        try:
            # Parse name into first and last name
            full_name = patient_data.get("name", "")
            name_parts = full_name.split(" ", 1) if full_name else ["", ""]
            first_name = name_parts[0] if len(name_parts) > 0 else ""
            last_name = name_parts[1] if len(name_parts) > 1 else ""
            
            if self.postgres_available:
                cursor.execute('''
                    INSERT INTO patient (patient_id, name, first_name, last_name, dob, gender, address, phone)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                ''', (
                    patient_data.get("patient_id", ""),
                    full_name,
                    first_name,
                    last_name,
                    patient_data.get("dob", ""),
                    patient_data.get("gender", ""),
                    patient_data.get("address", ""),
                    patient_data.get("phone", "")
                ))
                return cursor.fetchone()[0]
            else:
                cursor.execute('''
                    INSERT INTO patient (patient_id, name, first_name, last_name, dob, gender, address, phone)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    patient_data.get("patient_id", ""),
                    full_name,
                    first_name,
                    last_name,
                    patient_data.get("dob", ""),
                    patient_data.get("gender", ""),
                    patient_data.get("address", ""),
                    patient_data.get("phone", "")
                ))
                return cursor.lastrowid
            
        except Exception as e:
            logger.error(f"Patient insertion failed: {e}")
            return None
    
    def _insert_visit(self, cursor, visit_data: Dict[str, Any], patient_id: int) -> Optional[int]:
        """Insert visit data and return visit ID"""
        try:
            if self.postgres_available:
                cursor.execute('''
                    INSERT INTO visit (visit_type, referring_provider, encounter_number, admission_datetime, patient_id)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                ''', (
                    visit_data.get("visit_type", ""),
                    visit_data.get("referring_provider", ""),
                    visit_data.get("encounter_number", ""),
                    visit_data.get("admission_datetime", ""),
                    patient_id
                ))
                return cursor.fetchone()[0]
            else:
                cursor.execute('''
                    INSERT INTO visit (visit_type, referring_provider, encounter_number, admission_datetime, patient_id)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    visit_data.get("visit_type", ""),
                    visit_data.get("referring_provider", ""),
                    visit_data.get("encounter_number", ""),
                    visit_data.get("admission_datetime", ""),
                    patient_id
                ))
                return cursor.lastrowid
            
        except Exception as e:
            logger.error(f"Visit insertion failed: {e}")
            return None
    
    def _insert_lab_order(self, cursor, order_data: Dict[str, Any], visit_id: int) -> Optional[int]:
        """Insert lab order data and return order ID"""
        try:
            if self.postgres_available:
                cursor.execute('''
                    INSERT INTO lab_order (order_control, order_number, ordering_provider, lab_test_ordered,
                                         collection_datetime, received_datetime, reported_datetime, 
                                         special_note, cpt_loinc_code, visit_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                ''', (
                    order_data.get("order_control", ""),
                    order_data.get("order_number", ""),
                    order_data.get("ordering_provider", ""),
                    order_data.get("lab_test_ordered", ""),
                    order_data.get("collection_datetime", ""),
                    order_data.get("received_datetime", ""),
                    order_data.get("reported_datetime", ""),
                    order_data.get("special_note", ""),
                    order_data.get("cpt_loinc_code", ""),
                    visit_id
                ))
                return cursor.fetchone()[0]
            else:
                cursor.execute('''
                    INSERT INTO lab_order (order_control, order_number, ordering_provider, lab_test_ordered,
                                         collection_datetime, received_datetime, reported_datetime, 
                                         special_note, cpt_loinc_code, visit_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    order_data.get("order_control", ""),
                    order_data.get("order_number", ""),
                    order_data.get("ordering_provider", ""),
                    order_data.get("lab_test_ordered", ""),
                    order_data.get("collection_datetime", ""),
                    order_data.get("received_datetime", ""),
                    order_data.get("reported_datetime", ""),
                    order_data.get("special_note", ""),
                    order_data.get("cpt_loinc_code", ""),
                    visit_id
                ))
                return cursor.lastrowid
            
        except Exception as e:
            logger.error(f"Lab order insertion failed: {e}")
            return None
    
    def _insert_lab_result(self, cursor, lab_result: Dict[str, Any], order_id: int) -> bool:
        """Insert lab result data"""
        try:
            if self.postgres_available:
                cursor.execute('''
                    INSERT INTO lab_result (test_name, value, units, reference_range, flag, notes, order_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                ''', (
                    lab_result.get("test_name", ""),
                    lab_result.get("value", ""),
                    lab_result.get("units", ""),
                    lab_result.get("reference_range", ""),
                    lab_result.get("flag", ""),
                    lab_result.get("notes", ""),
                    order_id
                ))
            else:
                cursor.execute('''
                    INSERT INTO lab_result (test_name, value, units, reference_range, flag, notes, order_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    lab_result.get("test_name", ""),
                    lab_result.get("value", ""),
                    lab_result.get("units", ""),
                    lab_result.get("reference_range", ""),
                    lab_result.get("flag", ""),
                    lab_result.get("notes", ""),
                    order_id
                ))
            
            return True
            
        except Exception as e:
            logger.error(f"Lab result insertion failed: {e}")
            return False
    
    def create_database_if_ready(self, structured_data: Dict[str, Any], 
                                original_message: str,
                                confidence: float = 0.7) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Main interface function to create database when data quality is 100%
        """
        try:
            # Step 1: Check if data is ready for database
            is_ready, quality_info = self.check_data_quality_for_database(
                structured_data, original_message, confidence
            )
            
            if not is_ready:
                missing_sections = quality_info.get("missing_sections", [])
                missing_info = []
                for section in missing_sections:
                    if section.get("section") == "data_quality":
                        missing_info.append(f"Data quality issues: {section.get('fields', [])}")
                    else:
                        section_name = section.get("section", "unknown")
                        required = section.get("required", 0)
                        actual = section.get("actual", 0)
                        missing_info.append(f"{section_name}: {actual:.1%} (required: {required:.1%})")
                
                return False, f"Data not ready for database. Issues: {'; '.join(missing_info)}", quality_info
            
            # Step 2: Insert structured data
            success = self.insert_structured_data(structured_data)
            
            if not success:
                return False, "Failed to insert structured data into database", quality_info
            
            # Step 3: Get final status
            status = self.get_database_status()
            
            details = {
                "quality_check": quality_info,
                "database_status": status,
                "record_counts": status.get("record_counts", {}),
                "total_records": status.get("total_records", 0)
            }
            
            return True, f"Structured data inserted successfully into database", details
            
        except Exception as e:
            return False, f"Database creation error: {str(e)}", {"error": str(e)}
    
    def get_database_status(self) -> Dict[str, Any]:
        """Get current database status and statistics"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Get record counts for all tables
            tables = ["patient", "visit", "lab_order", "lab_result", "mapped_records"]
            counts = {}
            
            for table in tables:
                if self.postgres_available:
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                else:
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                counts[table] = cursor.fetchone()[0]
            
            conn.close()
            
            return {
                "exists": True,
                "database_type": "PostgreSQL" if self.postgres_available else "SQLite",
                "record_counts": counts,
                "total_records": sum(counts.values())
            }
            
        except Exception as e:
            logger.error(f"Database status check failed: {e}")
            return {
                "exists": False,
                "error": str(e)
            }
    
    def get_database_button_status(self, structured_data: Dict[str, Any], 
                                  original_message: str,
                                  confidence: float = 0.7) -> Dict[str, Any]:
        """
        Get status information for database creation button
        """
        try:
            is_ready, quality_info = self.check_data_quality_for_database(
                structured_data, original_message, confidence
            )
            
            completeness_scores = quality_info.get("completeness_scores", {})
            
            # Calculate overall completeness
            sections = ["patient", "visit", "order", "lab_results"]
            total_score = 0
            section_count = 0
            
            for section in sections:
                section_data = completeness_scores.get(section, {})
                score = section_data.get("completeness_score", 0.0)
                total_score += score
                section_count += 1
            
            overall_completeness = total_score / section_count if section_count > 0 else 0.0
            
            return {
                "button_enabled": is_ready,
                "overall_completeness": overall_completeness,
                "section_scores": {
                    section: completeness_scores.get(section, {}).get("completeness_score", 0.0)
                    for section in sections
                },
                "missing_sections": quality_info.get("missing_sections", []),
                "quality_issues": quality_info.get("quality_issues", {}),
                "message": "Ready for database creation" if is_ready else "Data quality issues detected",
                "database_type": "PostgreSQL" if self.postgres_available else "SQLite"
            }
            
        except Exception as e:
            logger.error(f"Database button status check failed: {e}")
            return {
                "button_enabled": False,
                "overall_completeness": 0.0,
                "section_scores": {},
                "missing_sections": [],
                "quality_issues": {},
                "message": f"Error checking data quality: {str(e)}",
                "database_type": "Unknown"
            }


# Convenience functions for backward compatibility and easy usage
def create_database_if_ready(structured_data: Dict[str, Any], 
                           original_message: str,
                           db_path: str = "hl7_data.db",
                           confidence: float = 0.7) -> Tuple[bool, str, Dict[str, Any]]:
    """Convenience function to create database when data quality is 100%"""
    db = Database(use_sqlite_fallback=True)
    return db.create_database_if_ready(structured_data, original_message, confidence)


def get_database_button_status(structured_data: Dict[str, Any], 
                             original_message: str,
                             confidence: float = 0.7) -> Dict[str, Any]:
    """Convenience function to get database button status"""
    db = Database(use_sqlite_fallback=True)
    return db.get_database_button_status(structured_data, original_message, confidence)


def get_database_status() -> Dict[str, Any]:
    """Convenience function to get database status"""
    db = Database(use_sqlite_fallback=True)
    return db.get_database_status()