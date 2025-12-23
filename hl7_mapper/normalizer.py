"""
Deterministic Value Normalizer for HL7 Mapper
Used for both training label generation and inference post-processing
"""

import json
import re
import os
from datetime import datetime
from typing import Dict, Any, Optional, Union

class HL7Normalizer:
    def __init__(self, config_path: str = None):
        """Initialize the HL7 normalizer with configuration"""
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), 'normalization_config.json')
        
        self.config = self._load_config(config_path)
        self._compile_patterns()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load normalization configuration"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading normalization config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration if file loading fails"""
        return {
            "datetime_formats": ["YYYY-MM-DD HH:mm:ss", "YYYY-MM-DD"],
            "units_map": {
                "nl": "/nL", "/nl": "/nL", "g/dl": "g/dL", "g/dL": "g/dL",
                "fl": "fL", "fL": "fL", "pg": "pg", "%": "%",
                "pl": "/pL", "/pl": "/pL"
            },
            "flags_map": {
                "H": "H", "L": "L", "N": "N", "–": "N", "-": "N", "": "N",
                "normal": "N", "none": "N", "Normal": "N", "None": "N"
            },
            "visit_type_map": {
                "Outpatient (O)": "O", "O": "O", "Inpatient (I)": "I", "I": "I",
                "Emergency (E)": "E", "E": "E"
            },
            "reference_range_patterns": [
                {"pattern": "–", "replacement": "-"},
                {"pattern": "—", "replacement": "-"}
            ],
            "name_cleanup_patterns": [
                {"pattern": "[^A-Za-z0-9\\s\\-\\']", "replacement": ""},
                {"pattern": "\\s+", "replacement": " "}
            ],
            "id_cleanup_patterns": [
                {"pattern": "[^A-Za-z0-9]", "replacement": ""}
            ]
        }
    
    def _compile_patterns(self):
        """Compile regex patterns for better performance"""
        self.name_patterns = []
        for pattern_config in self.config.get("name_cleanup_patterns", []):
            self.name_patterns.append(re.compile(pattern_config["pattern"]))
        
        self.id_patterns = []
        for pattern_config in self.config.get("id_cleanup_patterns", []):
            self.id_patterns.append(re.compile(pattern_config["pattern"]))
    
    def normalize_datetime(self, value: str) -> str:
        """Normalize date/time values to ISO format"""
        if not value or not value.strip():
            return ""
        
        value = value.strip()
        
        # Try different input formats
        input_formats = [
            ("%Y%m%d%H%M%S", True),   # YYYYMMDDHHMMSS
            ("%Y%m%d", False),        # YYYYMMDD
            ("%Y-%m-%d %H:%M:%S", True),  # YYYY-MM-DD HH:MM:SS
            ("%Y-%m-%d", False),      # YYYY-MM-DD
            ("%m/%d/%Y %H:%M:%S", True),  # MM/DD/YYYY HH:MM:SS
            ("%m/%d/%Y", False),      # MM/DD/YYYY
            ("%d/%m/%Y %H:%M:%S", True),  # DD/MM/YYYY HH:MM:SS
            ("%d/%m/%Y", False)       # DD/MM/YYYY
        ]
        
        for fmt, has_time in input_formats:
            try:
                dt = datetime.strptime(value, fmt)
                # Return in ISO format
                if has_time:
                    return dt.strftime("%Y-%m-%d %H:%M:%S")
                else:
                    return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue
        
        # If no format matches, return original value
        return value
    
    def normalize_units(self, value: str) -> str:
        """Normalize units to canonical format"""
        if not value or not value.strip():
            return ""
        
        value = value.strip().lower()
        units_map = self.config.get("units_map", {})
        
        # Direct mapping
        if value in units_map:
            return units_map[value]
        
        # Try partial matching
        for key, canonical in units_map.items():
            if key in value or value in key:
                return canonical
        
        # Return original if no mapping found
        return value
    
    def normalize_flags(self, value: str) -> str:
        """Normalize flags to {H, L, N} format"""
        if not value or not value.strip():
            return "N"
        
        value = value.strip()
        flags_map = self.config.get("flags_map", {})
        
        # Direct mapping
        if value in flags_map:
            return flags_map[value]
        
        # Case-insensitive mapping
        value_lower = value.lower()
        for key, canonical in flags_map.items():
            if key.lower() == value_lower:
                return canonical
        
        # Check for flag indicators
        if "high" in value_lower or "h" in value_lower:
            return "H"
        elif "low" in value_lower or "l" in value_lower:
            return "L"
        else:
            return "N"
    
    def normalize_visit_type(self, value: str) -> str:
        """Normalize visit types to canonical format"""
        if not value or not value.strip():
            return ""
        
        value = value.strip()
        visit_type_map = self.config.get("visit_type_map", {})
        
        # Direct mapping
        if value in visit_type_map:
            return visit_type_map[value]
        
        # Try partial matching
        for key, canonical in visit_type_map.items():
            if key in value or value in key:
                return canonical
        
        # Extract single letter if present
        match = re.search(r'\(([A-Z])\)', value)
        if match:
            return match.group(1)
        
        return value
    
    def normalize_names(self, value: str) -> str:
        """Normalize names by removing punctuation noise"""
        if not value or not value.strip():
            return ""
        
        value = value.strip()
        
        # Apply name cleanup patterns
        for pattern in self.name_patterns:
            value = pattern.sub("", value)
        
        # Clean up extra whitespace
        value = re.sub(r'\s+', ' ', value).strip()
        
        return value
    
    def normalize_ids(self, value: str) -> str:
        """Normalize IDs by removing punctuation"""
        if not value or not value.strip():
            return ""
        
        value = value.strip()
        
        # Apply ID cleanup patterns
        for pattern in self.id_patterns:
            value = pattern.sub("", value)
        
        return value
    
    def normalize_reference_ranges(self, value: str) -> str:
        """Normalize reference ranges by standardizing dashes"""
        if not value or not value.strip():
            return ""
        
        value = value.strip()
        
        # Apply reference range patterns
        for pattern_config in self.config.get("reference_range_patterns", []):
            pattern = pattern_config["pattern"]
            replacement = pattern_config["replacement"]
            value = value.replace(pattern, replacement)
        
        return value
    
    def normalize_field(self, field_name: str, value: str) -> str:
        """Normalize a field value based on its type"""
        if not value or not value.strip():
            return ""
        
        # Determine field type and apply appropriate normalization
        field_lower = field_name.lower()
        
        # Date/time fields
        if any(keyword in field_lower for keyword in ['date', 'time', 'datetime', 'dob']):
            return self.normalize_datetime(value)
        
        # Units fields
        elif 'units' in field_lower:
            return self.normalize_units(value)
        
        # Flag fields
        elif 'flag' in field_lower:
            return self.normalize_flags(value)
        
        # Visit type fields
        elif 'visit_type' in field_lower:
            return self.normalize_visit_type(value)
        
        # Name fields
        elif any(keyword in field_lower for keyword in ['name', 'provider']):
            return self.normalize_names(value)
        
        # ID fields
        elif 'id' in field_lower or 'number' in field_lower:
            return self.normalize_ids(value)
        
        # Reference range fields
        elif 'range' in field_lower or 'reference' in field_lower:
            return self.normalize_reference_ranges(value)
        
        # Default: return original value
        return value.strip()
    
    def normalize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize an entire record"""
        normalized_record = {}
        
        for field_name, value in record.items():
            if isinstance(value, str):
                normalized_record[field_name] = self.normalize_field(field_name, value)
            elif isinstance(value, list):
                # Handle list of results (e.g., lab results)
                normalized_record[field_name] = []
                for item in value:
                    if isinstance(item, dict):
                        normalized_item = {}
                        for sub_field, sub_value in item.items():
                            if isinstance(sub_value, str):
                                normalized_item[sub_field] = self.normalize_field(sub_field, sub_value)
                            else:
                                normalized_item[sub_field] = sub_value
                        normalized_record[field_name].append(normalized_item)
                    else:
                        normalized_record[field_name].append(item)
            else:
                normalized_record[field_name] = value
        
        return normalized_record
    
    def get_normalization_stats(self) -> Dict[str, Any]:
        """Get statistics about normalization configuration"""
        return {
            "datetime_formats": len(self.config.get("datetime_formats", [])),
            "units_mappings": len(self.config.get("units_map", {})),
            "flags_mappings": len(self.config.get("flags_map", {})),
            "visit_type_mappings": len(self.config.get("visit_type_map", {})),
            "reference_range_patterns": len(self.config.get("reference_range_patterns", [])),
            "name_cleanup_patterns": len(self.config.get("name_cleanup_patterns", [])),
            "id_cleanup_patterns": len(self.config.get("id_cleanup_patterns", []))
        }

def main():
    """Test the normalizer with sample data"""
    normalizer = HL7Normalizer()
    
    # Test data
    test_data = {
        "patient_dob": "19660323",
        "admission_datetime": "20220215000000",
        "patient_name": "RIVERA^JOSHUA^",
        "patient_id": "14835^^^MIE&1.2.840.114398.1.100&ISO^MR",
        "visit_type": "Outpatient (O)",
        "units": "/nl",
        "flag": "H",
        "reference_range": "3.8–11.0",
        "provider_name": "Dr. JESSICA (ID: CLARK)"
    }
    
    print("=== HL7 Normalizer Test ===")
    print()
    
    # Test individual fields
    print("Individual Field Normalization:")
    for field, value in test_data.items():
        normalized = normalizer.normalize_field(field, value)
        print(f"  {field}: '{value}' -> '{normalized}'")
    
    print()
    
    # Test entire record
    print("Record Normalization:")
    normalized_record = normalizer.normalize_record(test_data)
    for field, value in normalized_record.items():
        print(f"  {field}: '{value}'")
    
    print()
    
    # Show configuration stats
    stats = normalizer.get_normalization_stats()
    print("Normalization Configuration:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
