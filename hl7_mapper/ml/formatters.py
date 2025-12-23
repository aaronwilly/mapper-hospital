"""
Formatting utilities for HL7 data extraction
"""
from typing import List

def format_patient_name(name_parts: List[str]) -> str:
    """Format patient name from HL7 components to proper format"""
    if len(name_parts) < 2:
        return " ".join(name_parts)
    
    last_name = name_parts[0].strip()
    first_name = name_parts[1].strip()
    middle_name = name_parts[2].strip() if len(name_parts) > 2 else ""
    
    # Format: "First Middle Last" with proper capitalization
    name_parts_formatted = []
    
    if first_name:
        name_parts_formatted.append(first_name.title())
    
    if middle_name:
        # Add middle initial with period
        name_parts_formatted.append(f"{middle_name[0].title()}.")
    
    if last_name:
        name_parts_formatted.append(last_name.title())
    
    return " ".join(name_parts_formatted)

def format_patient_address(address_parts: List[str]) -> str:
    """Format patient address from HL7 components to proper format"""
    # Filter out empty strings and country codes (USA, etc.)
    address_parts_clean = []
    for part in address_parts:
        part_str = str(part).strip()
        # Skip empty strings and country codes
        if part_str and part_str.upper() not in ["USA", "US", "UNITED STATES", "UNITED STATES OF AMERICA"]:
            address_parts_clean.append(part_str)
    
    if len(address_parts_clean) < 1:
        return ""
    
    if len(address_parts_clean) < 3:
        return ", ".join([part for part in address_parts_clean if part])
    
    street = address_parts_clean[0] if len(address_parts_clean) > 0 else ""
    street2 = address_parts_clean[1] if len(address_parts_clean) > 1 and address_parts_clean[1] else ""
    city = address_parts_clean[2] if len(address_parts_clean) > 2 else ""
    state = address_parts_clean[3] if len(address_parts_clean) > 3 else ""
    zip_code = address_parts_clean[4] if len(address_parts_clean) > 4 else ""
    
    # Format street address
    street_address = street
    if street2:
        street_address += f" {street2}"
    
    # Format: "123 Street, City, State Zip"
    address_components = []
    
    if street_address:
        address_components.append(street_address.title())
    
    if city:
        address_components.append(city.title())
    
    if state and zip_code:
        address_components.append(f"{state.upper()} {zip_code}")
    elif state:
        address_components.append(state.upper())
    elif zip_code:
        address_components.append(zip_code)
    
    return ", ".join(address_components)

def format_datetime(dt_value, include_seconds=True):
    """Format datetime value with proper padding and error handling"""
    if not dt_value:
        return ""
    
    dt_str = str(dt_value).strip()
    
    # Handle different datetime formats
    if len(dt_str) >= 14:
        # Full datetime: YYYYMMDDHHMMSS
        year = dt_str[:4]
        month = dt_str[4:6].zfill(2)
        day = dt_str[6:8].zfill(2)
        hour = dt_str[8:10].zfill(2)
        minute = dt_str[10:12].zfill(2)
        second = dt_str[12:14].zfill(2) if len(dt_str) >= 14 else "00"
        
        if include_seconds:
            return f"{year}-{month}-{day} {hour}:{minute}:{second}"
        else:
            return f"{year}-{month}-{day} {hour}:{minute}"
    
    elif len(dt_str) >= 12:
        # Date and time without seconds: YYYYMMDDHHMM
        year = dt_str[:4]
        month = dt_str[4:6].zfill(2)
        day = dt_str[6:8].zfill(2)
        hour = dt_str[8:10].zfill(2)
        minute = dt_str[10:12].zfill(2)
        
        if include_seconds:
            return f"{year}-{month}-{day} {hour}:{minute}:00"
        else:
            return f"{year}-{month}-{day} {hour}:{minute}"
    
    elif len(dt_str) >= 8:
        # Date only: YYYYMMDD
        year = dt_str[:4]
        month = dt_str[4:6].zfill(2)
        day = dt_str[6:8].zfill(2)
        
        if include_seconds:
            return f"{year}-{month}-{day} 00:00:00"
        else:
            return f"{year}-{month}-{day} 00:00"
    
    # If format is not recognized, return original value
    return dt_str

def process_special_note(raw_note: str) -> str:
    """Process special note to extract meaningful information"""
    if not raw_note or raw_note.strip() == "":
        return ""
    
    # Remove any list formatting and extract meaningful content
    note = raw_note.strip()
    
    # Handle list format like "['71', 'DUCK', 'DONALD']"
    if note.startswith('[') and note.endswith(']'):
        # Extract content from list format
        content = note[1:-1]  # Remove brackets
        # Remove quotes and split by comma
        items = [item.strip().strip("'\"") for item in content.split(',')]
        # Join meaningful parts
        if len(items) >= 2:
            # If we have ID and name components, format them
            if len(items) >= 3:
                return f"{items[2]} {items[1]} (ID: {items[0]})"
            else:
                return f"{items[1]} (ID: {items[0]})"
        else:
            return " ".join(items)
    
    # Handle other special note patterns
    note_lower = note.lower()
    
    # Check for fasting information
    if 'fasting' in note_lower:
        if 'no' in note_lower or 'false' in note_lower:
            return "Fasting: No"
        elif 'yes' in note_lower or 'true' in note_lower:
            return "Fasting: Yes"
        else:
            return f"Fasting: {note}"
    
    # Check for other common patterns
    if 'stat' in note_lower:
        return "STAT Order"
    
    if 'urgent' in note_lower:
        return "Urgent Order"
    
    # Return processed note or original if no patterns match
    return note

