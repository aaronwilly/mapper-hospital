"""
Frozen Target Schema Definition for HL7 Mapper
This defines the stable database schema and label mapping for ML training
"""

# Frozen Database Schema - DO NOT CHANGE
TARGET_SCHEMA = {
    "patient": {
        "patient_id": "PATIENT_ID",
        "first_name": "PATIENT_FIRST_NAME",
        "last_name": "PATIENT_LAST_NAME", 
        "dob": "PATIENT_DOB",
        "gender": "PATIENT_GENDER",
        "address": "PATIENT_ADDRESS",
        "phone": "PATIENT_PHONE"
    },
    "visit": {
        "visit_type": "VISIT_TYPE",
        "referring_provider": "REFERRING_PROVIDER",
        "encounter_number": "ENCOUNTER_NUMBER",
        "admission_datetime": "ADMISSION_DATETIME"
    },
    "order": {
        "order_control": "ORDER_CONTROL",
        "order_number": "ORDER_NUMBER",
        "ordering_provider": "ORDERING_PROVIDER",
        "lab_test_ordered": "LAB_TEST_ORDERED",
        "collection_datetime": "COLLECTION_DATETIME",
        "received_datetime": "RECEIVED_DATETIME", 
        "reported_datetime": "REPORTED_DATETIME",
        "special_note": "SPECIAL_NOTE",
        "cpt_loinc_code": "CPT_LOINC_CODE"
    },
    "lab_results": {
        "test_name": "RESULT_TEST_NAME",
        "value": "RESULT_VALUE",
        "units": "RESULT_UNITS", 
        "reference_range": "RESULT_RANGE",
        "flag": "RESULT_FLAG",
        "notes": "RESULT_NOTES"
    }
}

def generate_label_map():
    """
    Generate BIO-tagged label map from frozen schema
    Returns: dict with label -> id mapping
    """
    label_map = {}
    label_id = 1
    
    # Add O (Outside) tag first
    label_map["O"] = 0
    
    # Generate BIO tags for each field
    for table_name, fields in TARGET_SCHEMA.items():
        for field_name, label_name in fields.items():
            # Begin tag
            label_map[f"B-{label_name}"] = label_id
            label_id += 1
            
            # Inside tag  
            label_map[f"I-{label_name}"] = label_id
            label_id += 1
    
    # Add padding tag
    label_map["[PAD]"] = label_id
    
    return label_map

def get_field_mapping():
    """
    Get mapping from database field path to label name
    Returns: dict with "table.field" -> "LABEL_NAME"
    """
    field_mapping = {}
    
    for table_name, fields in TARGET_SCHEMA.items():
        for field_name, label_name in fields.items():
            field_path = f"{table_name}.{field_name}"
            field_mapping[field_path] = label_name
    
    return field_mapping

def get_all_labels():
    """
    Get list of all label names (without BIO prefixes)
    Returns: list of label names
    """
    labels = []
    for table_name, fields in TARGET_SCHEMA.items():
        for field_name, label_name in fields.items():
            labels.append(label_name)
    return sorted(labels)

def validate_schema():
    """
    Validate that schema is properly defined
    Returns: bool
    """
    try:
        label_map = generate_label_map()
        field_mapping = get_field_mapping()
        labels = get_all_labels()
        
        # Check for duplicates
        if len(set(labels)) != len(labels):
            print("ERROR: Duplicate labels found in schema")
            return False
            
        # Check label map completeness
        expected_labels = len(labels) * 2 + 2  # B- and I- tags + O + PAD
        if len(label_map) != expected_labels:
            print(f"ERROR: Label map size mismatch. Expected {expected_labels}, got {len(label_map)}")
            return False
            
        print(f"Schema validation passed:")
        print(f"   - Tables: {len(TARGET_SCHEMA)}")
        print(f"   - Fields: {len(labels)}")
        print(f"   - Labels: {len(label_map)}")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Schema validation failed: {e}")
        return False

if __name__ == "__main__":
    # Test schema generation
    print("=== HL7 Mapper Target Schema ===")
    print()
    
    # Show schema structure
    print("Database Schema:")
    for table_name, fields in TARGET_SCHEMA.items():
        print(f"  {table_name}:")
        for field_name, label_name in fields.items():
            print(f"    {field_name} -> {label_name}")
    print()
    
    # Generate and show label map
    label_map = generate_label_map()
    print("Label Map (BIO tags):")
    for label, label_id in sorted(label_map.items(), key=lambda x: x[1]):
        print(f"  {label}: {label_id}")
    print()
    
    # Validate schema
    validate_schema()
