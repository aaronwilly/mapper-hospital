#!/usr/bin/env python3

"""
Outlier Analysis Module for HL7 Mapping Results

This module provides outlier detection and analysis for HL7 mapping predictions,
helping to identify unusual patterns, anomalies, or potential issues in the mapping process.
"""

import json
import re
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import statistics


class OutlierAnalyzer:
    """Analyzes HL7 mapping results for outliers and anomalies"""
    
    def __init__(self):
        self.historical_data = []
        self.field_patterns = defaultdict(list)
        self.field_statistics = {}
        
    def analyze_prediction(self, prediction_result: Dict[str, Any], 
                          original_message: str, 
                          confidence: float,
                          historical_records: List[Dict] = None,
                          message_type: str = None,
                          parsed_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyze a single prediction for outliers and anomalies
        
        Args:
            prediction_result: The structured prediction result
            original_message: The original HL7 message
            confidence: The confidence score
            historical_records: Previous prediction records for comparison
            message_type: Message type (ORU, RAD, ADT) for appropriate field analysis
            parsed_data: Parsed HL7 message data for dynamic field analysis
            
        Returns:
            Dictionary containing outlier analysis results
        """
        analysis = {
            "timestamp": datetime.now().isoformat(),
            "confidence": confidence,
            "outliers": [],
            "warnings": [],
            "recommendations": [],
            "field_analysis": {},
            "quality_metrics": {}
        }
        
        # Detect message type if not provided
        if not message_type:
            message_type = self._detect_message_type_from_result(prediction_result, original_message)
        
        # Analyze field completeness - use parsed_data for dynamic analysis
        completeness_analysis = self._analyze_field_completeness(prediction_result, message_type, parsed_data)
        analysis["field_analysis"]["completeness"] = completeness_analysis
        
        # Analyze data quality
        quality_analysis = self._analyze_data_quality(prediction_result)
        analysis["field_analysis"]["quality"] = quality_analysis
        
        # Detect outliers based on field patterns
        pattern_outliers = self._detect_pattern_outliers(prediction_result)
        analysis["outliers"].extend(pattern_outliers)
        
        # Analyze confidence score
        confidence_analysis = self._analyze_confidence_score(confidence, historical_records)
        analysis["quality_metrics"]["confidence"] = confidence_analysis
        
        # Detect unusual field values
        value_outliers = self._detect_value_outliers(prediction_result)
        analysis["outliers"].extend(value_outliers)
        
        # Generate warnings and recommendations
        analysis["warnings"] = self._generate_warnings(analysis)
        analysis["recommendations"] = self._generate_recommendations(analysis)
        
        return analysis
    
    def _analyze_field_completeness(self, result: Dict[str, Any], message_type: str = None, parsed_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """Analyze completeness of different sections based on message type and actual input message structure"""
        completeness = {}
        
        # Detect message type if not provided
        if not message_type:
            message_type = self._detect_message_type_from_result(result)
        
        # Get expected fields from input message structure (if parsed_data available)
        # Pure ML approach - no hardcoded field analysis
        # Just analyze what's actually in the result
        expected_fields = {}
        
        # Determine sections based on message type
        if message_type == "ADT":
            sections = ["patient", "visit", "order", "insurance_results", "message"]
        else:
            sections = ["patient", "visit", "order", "lab_results", "message"]
        
        for section in sections:
            section_data = result.get(section, {})
            
            # Handle array sections (lab_results for ORU/RAD, insurance_results for ADT)
            if isinstance(section_data, list):
                if section == "insurance_results":
                    # ADT: Check insurance_results array based on what's actually in input
                    segment_types = [item.get("segment_type") for item in section_data if isinstance(item, dict)]
                    if expected_fields.get("insurance_results"):
                        required_segments = expected_fields["insurance_results"]
                    else:
                        required_segments = ["IN1", "IN2", "IN3"]  # Fallback
                    present_segments = [seg for seg in required_segments if seg in segment_types]
                    
                    completeness[section] = {
                        "present": len(section_data) > 0,
                        "count": len(section_data),
                        "required_segments_present": len(present_segments),
                        "required_segments_total": len(required_segments),
                        "segment_types": segment_types,
                        "completeness_score": len(present_segments) / len(required_segments) if required_segments else (1.0 if len(section_data) > 0 else 0.0)
                    }
                else:
                    # ORU/RAD: lab_results - check if expected based on input
                    if expected_fields.get("lab_results"):
                        completeness[section] = {
                            "present": len(section_data) > 0,
                            "count": len(section_data),
                            "completeness_score": 1.0 if len(section_data) > 0 else 0.0
                        }
                    else:
                        # No OBX in input, so lab_results not expected
                        completeness[section] = {
                            "present": False,
                            "count": 0,
                            "completeness_score": 1.0  # Not expected, so full score
                        }
            elif section == "message":
                # Message section - use expected fields from input
                if expected_fields.get("message"):
                    required_fields = expected_fields["message"]
                else:
                    # Fallback to all MSH fields
                    required_fields = ["sending_application", "sending_facility", "receiving_application", 
                                     "receiving_facility", "message_datetime", "message_type", 
                                     "message_control_id", "processing_id", "version"]
                
                present_fields = 0
                for field in required_fields:
                    if field in section_data and section_data[field] and str(section_data[field]).strip():
                        present_fields += 1
                
                completeness[section] = {
                    "present": len(section_data) > 0,
                    "field_count": len(section_data),
                    "required_fields_present": present_fields,
                    "required_fields_total": len(required_fields),
                    "completeness_score": present_fields / len(required_fields) if required_fields else 1.0
                }
            else:
                # For other sections, use expected fields from input message analysis
                if expected_fields.get(section):
                    required_fields = expected_fields[section]
                else:
                    # Fallback to static analysis based on message type
                    if section == "patient":
                        if message_type == "RAD":
                            required_fields = ["patient_id", "name", "dob", "gender"]
                        else:
                            required_fields = ["patient_id", "name", "dob", "gender", "address"]
                    elif section == "visit":
                        if message_type == "RAD":
                            required_fields = ["visit_type"]
                        elif message_type == "ADT":
                            required_fields = ["visit_type", "encounter_number", "referring_provider", "admission_datetime"]
                        else:
                            required_fields = ["visit_type", "referring_provider", "encounter_number"]
                    elif section == "order":
                        if message_type == "ADT":
                            required_fields = ["order_control", "order_number", "collection_datetime", "special_note", "observation_identifier"]
                        elif message_type == "RAD":
                            required_fields = ["order_control", "order_number", "lab_test_ordered", "collection_datetime", "ordering_provider", "cpt_loinc_code"]
                        else:
                            required_fields = ["order_control", "order_number", "ordering_provider", "lab_test_ordered", "collection_datetime", "special_note", "received_datetime", "reported_datetime", "cpt_loinc_code"]
                    else:
                        required_fields = []
                
                # Check both presence and quality
                present_fields = 0
                quality_issues = []
                
                for field in required_fields:
                    if field == "observation_identifier":
                        # Special handling for nested observation_identifier object
                        obs_id = section_data.get(field, {})
                        if isinstance(obs_id, dict) and obs_id.get("code") and obs_id.get("description"):
                            present_fields += 1
                    elif field in section_data and section_data[field] and str(section_data[field]).strip():
                        # Check if the field has quality issues
                        if section == "order" and self._is_malformed_field(field, str(section_data[field])):
                            quality_issues.append(field)
                        else:
                            present_fields += 1
                
                completeness[section] = {
                    "present": len(section_data) > 0,
                    "field_count": len(section_data),
                    "required_fields_present": present_fields,
                    "required_fields_total": len(required_fields),
                    "quality_issues": quality_issues,
                    "completeness_score": present_fields / len(required_fields) if required_fields else 1.0
                }
        
        return completeness
    
    def _detect_message_type_from_result(self, result: Dict[str, Any], original_message: str = None) -> str:
        """Detect message type from result structure or original message"""
        # Check for ADT-specific sections first
        if "insurance_results" in result or "message" in result:
            return "ADT"
        
        # Check order structure to infer message type
        order = result.get("order", {})
        
        # ADT: Has observation_identifier and special_note but no order_number, lab_test_ordered
        if "observation_identifier" in order and "special_note" in order and "order_number" not in order and "lab_test_ordered" not in order:
            return "ADT"
        
        # RAD: Has cpt_loinc_code but no received_datetime, reported_datetime, special_note
        if "cpt_loinc_code" in order and "received_datetime" not in order and "special_note" not in order:
            return "RAD"
        
        # ADT: Has special_note but no order_number, lab_test_ordered, cpt_loinc_code
        if "special_note" in order and "order_number" not in order and "lab_test_ordered" not in order and "cpt_loinc_code" not in order:
            return "ADT"
        
        # Check visit structure
        visit = result.get("visit", {})
        if "visit_type" in visit and "referring_provider" not in visit and "encounter_number" not in visit:
            return "RAD"
        
        # Check lab_results structure
        lab_results = result.get("lab_results", [])
        if lab_results:
            first_result = lab_results[0]
            # RAD: Only has test_name and notes, no value, units, reference_range, flag
            if "test_name" in first_result and "notes" in first_result and "value" not in first_result:
                return "RAD"
        
        # Default to ORU
        return "ORU"
    
    def _analyze_data_quality(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze data quality indicators"""
        quality = {
            "date_formats": [],
            "phone_formats": [],
            "address_formats": [],
            "numeric_values": [],
            "text_lengths": {}
        }
        
        # Analyze patient data quality
        patient = result.get("patient", {})
        if patient:
            # Check DOB format
            dob = patient.get("dob", "")
            if dob:
                quality["date_formats"].append(self._validate_date_format(dob))
            
            # Check phone format
            phone = patient.get("phone", "")
            if phone:
                quality["phone_formats"].append(self._validate_phone_format(phone))
            
            # Check address format
            address = patient.get("address", "")
            if address:
                quality["address_formats"].append(self._validate_address_format(address))
            
            # Check text lengths
            for field, value in patient.items():
                if isinstance(value, str):
                    quality["text_lengths"][f"patient_{field}"] = len(value)
        
        # Analyze order data quality
        order = result.get("order", {})
        if order:
            # Check datetime formats
            datetime_fields = ["collection_datetime", "received_datetime", "reported_datetime"]
            for field in datetime_fields:
                value = order.get(field, "")
                if value:
                    quality["date_formats"].append(self._validate_datetime_format(field, value))
            
            # Check for malformed data
            malformed_fields = []
            for field, value in order.items():
                if isinstance(value, str) and value.strip():
                    # Check for common malformed patterns
                    if self._is_malformed_field(field, value):
                        malformed_fields.append(field)
            
            if malformed_fields:
                quality["malformed_fields"] = malformed_fields
        
        # Analyze lab results
        lab_results = result.get("lab_results", [])
        for lab_result in lab_results:
            if isinstance(lab_result, dict):
                # Check numeric values
                value = lab_result.get("value")
                if value is not None:
                    try:
                        numeric_value = float(value)
                        quality["numeric_values"].append(numeric_value)
                    except (ValueError, TypeError):
                        pass
        
        return quality
    
    def _detect_pattern_outliers(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Detect outliers based on field patterns"""
        outliers = []
        
        # Check for unusual field combinations
        patient = result.get("patient", {})
        if patient:
            # Check if patient has name but no ID (unusual)
            if patient.get("name") and not patient.get("patient_id"):
                outliers.append({
                    "type": "missing_patient_id",
                    "severity": "medium",
                    "description": "Patient has name but missing patient ID",
                    "field": "patient.patient_id"
                })
            
            # Check for unusual name patterns
            name = patient.get("name", "")
            if name and len(name.split()) < 2:
                outliers.append({
                    "type": "incomplete_name",
                    "severity": "low",
                    "description": "Patient name appears incomplete (less than 2 words)",
                    "field": "patient.name",
                    "value": name
                })
        
        # Check order data
        order = result.get("order", {})
        if order:
            # Check for missing order number
            if not order.get("order_number"):
                outliers.append({
                    "type": "missing_order_number",
                    "severity": "high",
                    "description": "Order number is missing",
                    "field": "order.order_number"
                })
            
            # Check for unusual datetime patterns
            collection_dt = order.get("collection_datetime", "")
            if collection_dt:
                validation_result = self._validate_datetime_format("collection_datetime", collection_dt)
                if not validation_result["valid"]:
                    outliers.append({
                        "type": "invalid_datetime_format",
                        "severity": "medium",
                        "description": "Collection datetime format appears invalid",
                        "field": "order.collection_datetime",
                        "value": collection_dt
                    })
        
        return outliers
    
    def _detect_value_outliers(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Detect outliers in field values"""
        outliers = []
        
        # Analyze lab results for unusual values
        lab_results = result.get("lab_results", [])
        if lab_results:
            values = []
            for lab_result in lab_results:
                if isinstance(lab_result, dict):
                    value = lab_result.get("value")
                    if value is not None:
                        try:
                            numeric_value = float(value)
                            values.append(numeric_value)
                        except (ValueError, TypeError):
                            pass
            
            if values:
                # Check for extreme values (using simple statistical methods)
                mean_val = statistics.mean(values)
                if len(values) > 1:
                    stdev_val = statistics.stdev(values)
                    for i, value in enumerate(values):
                        if abs(value - mean_val) > 3 * stdev_val:
                            outliers.append({
                                "type": "extreme_lab_value",
                                "severity": "medium",
                                "description": f"Lab value {value} is more than 3 standard deviations from mean",
                                "field": f"lab_results[{i}].value",
                                "value": value,
                                "mean": mean_val,
                                "stdev": stdev_val
                            })
        
        return outliers
    
    def _analyze_confidence_score(self, confidence: float, historical_records: List[Dict] = None) -> Dict[str, Any]:
        """Analyze confidence score for outliers"""
        analysis = {
            "current_confidence": confidence,
            "is_low_confidence": confidence < 0.5,
            "is_high_confidence": confidence > 0.9,
            "historical_comparison": None
        }
        
        if historical_records and len(historical_records) > 0:
            historical_confidences = [record.get("confidence_score", 0) for record in historical_records]
            if historical_confidences:
                mean_confidence = statistics.mean(historical_confidences)
                analysis["historical_comparison"] = {
                    "mean_confidence": mean_confidence,
                    "confidence_vs_mean": confidence - mean_confidence,
                    "is_below_average": confidence < mean_confidence - 0.1,
                    "is_above_average": confidence > mean_confidence + 0.1
                }
        
        return analysis
    
    def _generate_warnings(self, analysis: Dict[str, Any]) -> List[str]:
        """Generate warnings based on analysis"""
        warnings = []
        
        # Low confidence warning
        if analysis["quality_metrics"]["confidence"]["is_low_confidence"]:
            warnings.append("Low confidence score detected - mapping may be unreliable")
        
        # Missing critical fields
        completeness = analysis["field_analysis"]["completeness"]
        if completeness.get("patient", {}).get("completeness_score", 0) < 0.5:
            warnings.append("Patient data completeness is low")
        
        if completeness.get("order", {}).get("completeness_score", 0) < 0.5:
            warnings.append("Order data completeness is low")
        
        # High severity outliers
        high_severity_outliers = [o for o in analysis["outliers"] if o.get("severity") == "high"]
        if high_severity_outliers:
            warnings.append(f"Found {len(high_severity_outliers)} high-severity outliers")
        
        return warnings
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []
        
        # Recommendations based on outliers
        for outlier in analysis["outliers"]:
            if outlier["type"] == "missing_patient_id":
                recommendations.append("Consider verifying patient ID extraction logic")
            elif outlier["type"] == "missing_order_number":
                recommendations.append("Review order number extraction from ORC/OBR segments")
            elif outlier["type"] == "invalid_datetime_format":
                recommendations.append("Check datetime parsing and formatting")
        
        # Recommendations based on completeness
        completeness = analysis["field_analysis"]["completeness"]
        if completeness.get("patient", {}).get("completeness_score", 0) < 0.8:
            recommendations.append("Improve patient data extraction completeness")
        
        if completeness.get("order", {}).get("completeness_score", 0) < 0.8:
            recommendations.append("Enhance order data extraction logic")
        
        # Confidence-based recommendations
        if analysis["quality_metrics"]["confidence"]["is_low_confidence"]:
            recommendations.append("Consider retraining the model with more diverse data")
        
        return recommendations
    
    def _validate_date_format(self, date_str: str) -> Dict[str, Any]:
        """Validate date format"""
        patterns = [
            r'^\d{4}-\d{2}-\d{2}$',  # YYYY-MM-DD
            r'^\d{8}$',              # YYYYMMDD
            r'^\d{2}/\d{2}/\d{4}$'   # MM/DD/YYYY
        ]
        
        for pattern in patterns:
            if re.match(pattern, date_str):
                return {"valid": True, "format": pattern}
        
        return {"valid": False, "format": "unknown"}
    
    def _validate_phone_format(self, phone_str: str) -> Dict[str, Any]:
        """Validate phone format"""
        # Remove common phone formatting characters
        cleaned = re.sub(r'[^\d]', '', phone_str)
        
        if len(cleaned) == 10:
            return {"valid": True, "format": "10_digits"}
        elif len(cleaned) == 11 and cleaned.startswith('1'):
            return {"valid": True, "format": "11_digits_with_country_code"}
        else:
            return {"valid": False, "format": "invalid_length"}
    
    def _validate_address_format(self, address_str: str) -> Dict[str, Any]:
        """Validate address format"""
        # Check if address has typical components (street, city, state, zip)
        parts = address_str.split(',')
        
        if len(parts) >= 3:
            return {"valid": True, "format": "street_city_state_zip"}
        elif len(parts) >= 2:
            return {"valid": True, "format": "street_city"}
        else:
            return {"valid": False, "format": "incomplete"}
    
    def _validate_datetime_format(self, field_name: str, datetime_str: str) -> Dict[str, Any]:
        """Validate datetime format"""
        if not datetime_str or not datetime_str.strip():
            return {"valid": False, "field": field_name, "value": datetime_str, "issue": "empty"}
        
        patterns = [
            r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$',  # YYYY-MM-DD HH:MM:SS
            r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$',        # YYYY-MM-DD HH:MM
            r'^\d{14}$'                                 # YYYYMMDDHHMMSS
        ]
        
        is_valid = any(re.match(pattern, datetime_str.strip()) for pattern in patterns)
        
        if is_valid:
            return {"valid": True, "field": field_name, "value": datetime_str, "format": "valid"}
        else:
            return {"valid": False, "field": field_name, "value": datetime_str, "issue": "invalid_format"}
    
    def _is_malformed_field(self, field_name: str, value: str) -> bool:
        """Check if a field contains malformed data"""
        if not value or not value.strip():
            return False
        
        # Check for common malformed patterns
        malformed_patterns = [
            r'Fast-in-g:',  # Malformed fasting note
            r'^\d{14}$',   # Raw datetime without formatting
            r'^[A-Z]$',    # Single letter flags in wrong fields
        ]
        
        for pattern in malformed_patterns:
            if re.search(pattern, value):
                # Don't flag order_number as malformed if it's just a number
                if field_name == "order_number" and value.strip().isdigit():
                    continue
                return True
        
        # Check for specific field issues
        if field_name == "received_datetime" and "Fast-in-g:" in value:
            return True
        if field_name == "reported_datetime" and len(value.strip()) == 1 and value.strip().isalpha():
            return True
        if field_name == "special_note" and value.strip() == "":
            return True
        
        # Don't flag order_number as malformed if it's just a number
        if field_name == "order_number" and value.strip().isdigit():
            return False
        
        return False


def analyze_prediction_outliers(prediction_result: Dict[str, Any], 
                               original_message: str, 
                               confidence: float,
                               historical_records: List[Dict] = None,
                               message_type: str = None,
                               parsed_data: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Convenience function to analyze a single prediction for outliers
    
    Args:
        prediction_result: The structured prediction result
        original_message: The original HL7 message
        confidence: The confidence score
        historical_records: Previous prediction records for comparison
        message_type: Message type (ORU, RAD, ADT) for appropriate field analysis
        parsed_data: Parsed HL7 message data for dynamic field analysis
        
    Returns:
        Dictionary containing outlier analysis results
    """
    analyzer = OutlierAnalyzer()
    return analyzer.analyze_prediction(prediction_result, original_message, confidence, historical_records, message_type, parsed_data)
