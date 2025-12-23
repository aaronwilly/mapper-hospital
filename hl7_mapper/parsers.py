"""
Message parsers for HL7 and XML formats
Includes tabular output parsing for training data
"""
import re
from lxml import etree
from typing import Dict, Any, List

class HL7Parser:
    def __init__(self):
        self.segment_delimiter = '\r'
        self.field_delimiter = '|'
        self.component_delimiter = '^'
        self.repetition_delimiter = '~'
        self.escape_delimiter = '\\'
        self.subcomponent_delimiter = '&'
    
    def parse(self, hl7_message: str) -> Dict[str, Any]:
        segments = hl7_message.strip().split(self.segment_delimiter)
        if len(segments) == 1:
            segments = hl7_message.strip().split('\n')
        
        parsed_data = {}
        
        for segment in segments:
            if not segment.strip():
                continue
            
            fields = segment.split(self.field_delimiter)
            if not fields:
                continue
            
            segment_name = fields[0]
            
            if segment_name not in parsed_data:
                parsed_data[segment_name] = []
            
            segment_fields = {}
            for i, field in enumerate(fields[1:], 1):
                if self.component_delimiter in field:
                    components = field.split(self.component_delimiter)
                    segment_fields[f"field_{i}"] = components
                else:
                    segment_fields[f"field_{i}"] = field
            
            parsed_data[segment_name].append(segment_fields)
        
        return parsed_data
    
    def extract_flat_features(self, hl7_message: str) -> Dict[str, str]:
        parsed = self.parse(hl7_message)
        features = {}
        
        for segment_name, segment_list in parsed.items():
            for idx, segment_data in enumerate(segment_list):
                for field_name, field_value in segment_data.items():
                    key = f"{segment_name}_{idx}_{field_name}"
                    if isinstance(field_value, list):
                        features[key] = '^'.join(str(v) for v in field_value)
                    else:
                        features[key] = str(field_value)
        
        return features


class XMLParser:
    def parse(self, xml_message: str) -> Dict[str, Any]:
        try:
            root = etree.fromstring(xml_message.encode('utf-8'))
            return self._element_to_dict(root)
        except Exception as e:
            return {'error': str(e)}
    
    def _element_to_dict(self, element) -> Dict[str, Any]:
        result = {}
        
        if element.text and element.text.strip():
            result['_text'] = element.text.strip()
        
        if element.attrib:
            result['_attributes'] = dict(element.attrib)
        
        for child in element:
            child_data = self._element_to_dict(child)
            
            if child.tag in result:
                if not isinstance(result[child.tag], list):
                    result[child.tag] = [result[child.tag]]
                result[child.tag].append(child_data)
            else:
                result[child.tag] = child_data
        
        return result
    
    def extract_flat_features(self, xml_message: str) -> Dict[str, str]:
        parsed = self.parse(xml_message)
        features = {}
        
        def flatten(data, prefix=''):
            if isinstance(data, dict):
                for key, value in data.items():
                    new_key = f"{prefix}_{key}" if prefix else key
                    flatten(value, new_key)
            elif isinstance(data, list):
                for idx, item in enumerate(data):
                    new_key = f"{prefix}_{idx}"
                    flatten(item, new_key)
            else:
                features[prefix] = str(data)
        
        flatten(parsed)
        return features


def extract_features_from_message(message: str, message_type: str = 'hl7') -> Dict[str, str]:
    """Extract features from HL7 or XML message"""
    if message_type == 'hl7':
        parser = HL7Parser()
        return parser.extract_flat_features(message)
    elif message_type == 'xml':
        parser = XMLParser()
        return parser.extract_flat_features(message)
    else:
        return {}


# Tabular Output Parser for Training Data
def parse_tabular_output(tabular_text: str) -> Dict[str, Any]:
    """Parse tabular output format into structured data"""
    lines = tabular_text.split('\n')
    parsed_data = {}
    
    # Track current section
    current_section = None
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        
        # Detect section headers
        if line.lower() == "patient information":
            current_section = "patient"
            continue
        elif line.lower() == "visit information":
            current_section = "visit"
            continue
        elif line.lower() == "order details":
            current_section = "order"
            continue
        elif line.lower() == "test results":
            current_section = "results"
            continue
        
        # Parse data lines
        if current_section == "patient":
            parsed_data.update(_parse_patient_section(lines, i))
        elif current_section == "visit":
            parsed_data.update(_parse_visit_section(lines, i))
        elif current_section == "order":
            parsed_data.update(_parse_order_section(lines, i))
        elif current_section == "results":
            parsed_data.update(_parse_results_section(lines, i))
    
    return parsed_data


def _parse_patient_section(lines: List[str], start_idx: int) -> Dict[str, str]:
    """Parse patient information section"""
    data = {}
    
    # Look for the data line (usually the line after headers)
    for i in range(start_idx, min(start_idx + 3, len(lines))):
        line = lines[i].strip()
        if line and not line.startswith("Patient ID"):
            # Split by tabs
            parts = line.split('\t')
            if len(parts) >= 4:
                data["Patient ID"] = parts[0].strip()
                data["Patient Name"] = parts[1].strip()
                data["Patient DOB"] = parts[2].strip()
                data["Patient Address"] = parts[3].strip()
            break
    
    return data


def _parse_visit_section(lines: List[str], start_idx: int) -> Dict[str, str]:
    """Parse visit information section"""
    data = {}
    
    # Look for the data line
    for i in range(start_idx, min(start_idx + 3, len(lines))):
        line = lines[i].strip()
        if line and not line.startswith("Visit Type"):
            # Split by tabs
            parts = line.split('\t')
            if len(parts) >= 4:
                data["Visit Type"] = parts[0].strip()
                data["Referring Provider"] = parts[1].strip()
                data["Encounter Number"] = parts[2].strip()
                data["Admission DateTime"] = parts[3].strip()
            break
    
    return data


def _parse_order_section(lines: List[str], start_idx: int) -> Dict[str, str]:
    """Parse order details section"""
    data = {}
    
    # Look for the data line
    for i in range(start_idx, min(start_idx + 3, len(lines))):
        line = lines[i].strip()
        if line and not line.startswith("Order Control"):
            # Split by tabs
            parts = line.split('\t')
            if len(parts) >= 10:
                data["Order Control"] = parts[0].strip()
                data["Order Number"] = parts[1].strip()
                data["Ordering Provider"] = parts[2].strip()
                data["Lab Test Ordered"] = parts[3].strip()
                data["Collection DateTime"] = parts[4].strip()
                data["Received DateTime"] = parts[5].strip()
                data["Reported DateTime"] = parts[6].strip()
                data["Special Note"] = parts[7].strip()
                data["CPT LOINC Code"] = parts[8].strip()
            break
    
    return data


def _parse_results_section(lines: List[str], start_idx: int) -> Dict[str, List[Dict[str, str]]]:
    """Parse test results section"""
    data = {"Test Results": []}
    
    # Skip header line and parse data lines
    for i in range(start_idx + 1, len(lines)):
        line = lines[i].strip()
        if line and not line.startswith("Test") and not line.startswith("**"):
            # Split by tabs
            parts = line.split('\t')
            if len(parts) >= 6:
                result = {
                    "Test Name": parts[0].strip().replace("**", ""),
                    "Value": parts[1].strip(),
                    "Units": parts[2].strip(),
                    "Reference Range": parts[3].strip(),
                    "Flag": parts[4].strip().replace("**", ""),
                    "Notes": parts[5].strip()
                }
                data["Test Results"].append(result)
        elif line.startswith("**"):
            # Handle test result lines with ** markers
            parts = line.split('\t')
            if len(parts) >= 6:
                result = {
                    "Test Name": parts[0].strip().replace("**", ""),
                    "Value": parts[1].strip(),
                    "Units": parts[2].strip(),
                    "Reference Range": parts[3].strip(),
                    "Flag": parts[4].strip().replace("**", ""),
                    "Notes": parts[5].strip()
                }
                data["Test Results"].append(result)
    
    return data
