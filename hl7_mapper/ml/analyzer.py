"""
Analysis functionality for HL7 Mapper - Pure ML Approach
No hardcoded extraction rules - all analysis based on ML model outputs
"""
from typing import Dict, Any


def calculate_confidence_score(mapper_instance, result: Dict[str, Any], parsed_data: Dict[str, Any] = None) -> float:
    """
    Calculate confidence score based purely on ML model outputs.
    Simple metric: number of non-empty fields / total output fields.
    No hardcoded field checking or segment-based rules.
    """
    if not result:
        return 0.0
    
    # Count total fields in the output structure
    total_fields = 0
    filled_fields = 0
    
    # Count patient fields
    patient = result.get("patient", {})
    for field_name, field_value in patient.items():
        total_fields += 1
        if field_value and str(field_value).strip() and str(field_value).strip().upper() not in ["N/A", "NA", "NONE", ""]:
            filled_fields += 1
    
    # Count visit fields
    visit = result.get("visit", {})
    for field_name, field_value in visit.items():
        total_fields += 1
        if field_value and str(field_value).strip() and str(field_value).strip().upper() not in ["N/A", "NA", "NONE", ""]:
            filled_fields += 1
    
    # Count order fields
    order = result.get("order", {})
    for field_name, field_value in order.items():
        total_fields += 1
        if field_value and str(field_value).strip() and str(field_value).strip().upper() not in ["N/A", "NA", "NONE", ""]:
            filled_fields += 1
    
    # Count message fields
    message = result.get("message", {})
    for field_name, field_value in message.items():
        total_fields += 1
        if field_value and str(field_value).strip() and str(field_value).strip().upper() not in ["N/A", "NA", "NONE", ""]:
            filled_fields += 1
    
    # Count lab_results (count as 1 field if present)
    lab_results = result.get("lab_results", [])
    total_fields += 1
    if isinstance(lab_results, list) and len(lab_results) > 0:
        filled_fields += 1
    
    # Count insurance_results (count as 1 field if present)
    insurance_results = result.get("insurance_results", [])
    total_fields += 1
    if isinstance(insurance_results, list) and len(insurance_results) > 0:
        filled_fields += 1
    
    # Calculate confidence: filled fields / total fields
    if total_fields == 0:
        return 0.0
    
    confidence = filled_fields / total_fields
    
    # Ensure confidence is between 0.0 and 1.0
    return max(0.0, min(1.0, confidence))
