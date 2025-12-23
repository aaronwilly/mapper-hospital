"""
Utility functions for HL7 Mapper
"""
import sys
from typing import Dict, Any

def debug_print(message):
    """Print debug message to stderr"""
    print(message, file=sys.stderr, flush=True)

def find_segment_key(parsed_data: Dict[str, Any], segment_name: str) -> str:
    """Find segment key in parsed data, handling newline prefixes"""
    for key in parsed_data.keys():
        if key.strip() == segment_name:
            return key
    return None

def get_segment(parsed_data: Dict[str, Any], segment_name: str, index: int = 0) -> Dict[str, Any]:
    """Get a specific segment from parsed data"""
    key = find_segment_key(parsed_data, segment_name)
    if key and parsed_data.get(key) and len(parsed_data[key]) > index:
        return parsed_data[key][index]
    return {}

