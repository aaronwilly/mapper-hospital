"""
Data Splitting Module for HL7 Mapper
Implements document-level splitting to prevent data leakage
"""

import os
import json
import random
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
import shutil

@dataclass
class SplitConfig:
    """Configuration for data splitting"""
    train_ratio: float = 0.7
    dev_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    ensure_diverse_test: bool = True
    min_test_samples: int = 5

@dataclass
class SplitResult:
    """Result of data splitting operation"""
    train_files: List[str]
    dev_files: List[str]
    test_files: List[str]
    split_stats: Dict[str, Any]
    success: bool
    message: str

class DataSplitter:
    """Handles document-level data splitting for training"""
    
    def __init__(self, config: SplitConfig = None):
        self.config = config or SplitConfig()
        self.training_data_folder = "training_data"
        self.dataset_folder = "dataset"
        
    def analyze_training_data(self) -> Dict[str, Any]:
        """Analyze training data to understand diversity"""
        analysis = {
            "total_files": 0,
            "file_pairs": [],
            "has_flags": 0,
            "has_units": 0,
            "different_providers": set(),
            "different_units": set(),
            "different_flags": set(),
            "file_diversity": {}
        }
        
        # Get all training files
        training_files = self._get_training_files()
        analysis["total_files"] = len(training_files)
        
        for file_info in training_files:
            try:
                # Read input and output files
                with open(file_info['input_path'], 'r', encoding='utf-8') as f:
                    hl7_content = f.read()
                
                with open(file_info['output_path'], 'r', encoding='utf-8') as f:
                    output_content = f.read()
                
                # Parse JSON output for analysis
                try:
                    output_json = json.loads(output_content)
                except json.JSONDecodeError:
                    output_json = {}
                
                # Analyze diversity
                file_diversity = self._analyze_file_diversity(hl7_content, output_json)
                analysis["file_diversity"][file_info['id']] = file_diversity
                
                # Count features
                if file_diversity["has_flags"]:
                    analysis["has_flags"] += 1
                if file_diversity["has_units"]:
                    analysis["has_units"] += 1
                
                analysis["different_providers"].update(file_diversity["providers"])
                analysis["different_units"].update(file_diversity["units"])
                analysis["different_flags"].update(file_diversity["flags"])
                
                analysis["file_pairs"].append({
                    "id": file_info['id'],
                    "input_path": file_info['input_path'],
                    "output_path": file_info['output_path'],
                    "diversity": file_diversity
                })
                
            except Exception as e:
                print(f"Error analyzing file {file_info['id']}: {e}")
                continue
        
        # Convert sets to lists for JSON serialization
        analysis["different_providers"] = list(analysis["different_providers"])
        analysis["different_units"] = list(analysis["different_units"])
        analysis["different_flags"] = list(analysis["different_flags"])
        
        return analysis
    
    def _analyze_file_diversity(self, hl7_content: str, output_json: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze diversity features in a single file pair"""
        diversity = {
            "has_flags": False,
            "has_units": False,
            "providers": set(),
            "units": set(),
            "flags": set(),
            "test_types": set(),
            "complexity_score": 0
        }
        
        # Analyze HL7 content
        lines = hl7_content.split('\n')
        for line in lines:
            if '|' in line:
                fields = line.split('|')
                if len(fields) > 0:
                    segment = fields[0]
                    
                    # Extract providers (PV1, ORC, OBR segments)
                    if segment in ['PV1', 'ORC', 'OBR']:
                        for field in fields[1:]:
                            if '^' in field:
                                provider_parts = field.split('^')
                                if len(provider_parts) >= 2:
                                    provider_name = provider_parts[1].strip()
                                    if provider_name:
                                        diversity["providers"].add(provider_name)
                    
                    # Extract test types (OBR segment)
                    if segment == 'OBR' and len(fields) > 4:
                        test_field = fields[4]
                        if '^' in test_field:
                            test_parts = test_field.split('^')
                            if len(test_parts) >= 2:
                                test_name = test_parts[1].strip()
                                if test_name:
                                    diversity["test_types"].add(test_name)
        
        # Analyze JSON output content
        if isinstance(output_json, dict):
            # Extract lab results
            lab_results = output_json.get("lab_results", [])
            if isinstance(lab_results, list):
                for result in lab_results:
                    if isinstance(result, dict):
                        # Extract units
                        units = result.get("units", "")
                        if units:
                            diversity["units"].add(units)
                            diversity["has_units"] = True
                        
                        # Extract flags
                        flag = result.get("flag", "")
                        if flag and flag != "N":
                            diversity["flags"].add(flag)
                            diversity["has_flags"] = True
                        
                        # Extract test names
                        test_name = result.get("test_name", "")
                        if test_name:
                            diversity["test_types"].add(test_name)
            
            # Extract providers from JSON
            visit = output_json.get("visit", {})
            if isinstance(visit, dict):
                referring_provider = visit.get("referring_provider", "")
                if referring_provider:
                    diversity["providers"].add(referring_provider)
            
            order = output_json.get("order", {})
            if isinstance(order, dict):
                ordering_provider = order.get("ordering_provider", "")
                if ordering_provider:
                    diversity["providers"].add(ordering_provider)
        
        # Calculate complexity score
        diversity["complexity_score"] = (
            len(diversity["providers"]) * 2 +
            len(diversity["units"]) * 1 +
            len(diversity["flags"]) * 3 +
            len(diversity["test_types"]) * 1
        )
        
        # Convert sets to lists
        diversity["providers"] = list(diversity["providers"])
        diversity["units"] = list(diversity["units"])
        diversity["flags"] = list(diversity["flags"])
        diversity["test_types"] = list(diversity["test_types"])
        
        return diversity
    
    def split_data(self, analysis: Dict[str, Any] = None) -> SplitResult:
        """Split data into train/dev/test sets"""
        try:
            if analysis is None:
                analysis = self.analyze_training_data()
            
            # Validate split ratios
            if not self._validate_split_ratios():
                return SplitResult([], [], [], {}, False, "Invalid split ratios")
            
            # Get file pairs
            file_pairs = analysis["file_pairs"]
            total_files = len(file_pairs)
            
            if total_files < 3:
                return SplitResult([], [], [], {}, False, "Need at least 3 files for splitting")
            
            # Set random seed for reproducibility
            random.seed(self.config.random_seed)
            
            # Shuffle files
            shuffled_files = file_pairs.copy()
            random.shuffle(shuffled_files)
            
            # Calculate split sizes
            train_size = int(total_files * self.config.train_ratio)
            dev_size = int(total_files * self.config.dev_ratio)
            test_size = total_files - train_size - dev_size
            
            # Ensure minimum test size
            if test_size < self.config.min_test_samples:
                test_size = self.config.min_test_samples
                train_size = total_files - dev_size - test_size
                if train_size < 1:
                    return SplitResult([], [], [], {}, False, "Cannot create valid splits with minimum test size")
            
            # Basic split
            train_files = shuffled_files[:train_size]
            dev_files = shuffled_files[train_size:train_size + dev_size]
            test_files = shuffled_files[train_size + dev_size:]
            
            # Ensure diverse test set if requested
            if self.config.ensure_diverse_test:
                train_files, dev_files, test_files = self._ensure_diverse_test_set(
                    train_files, dev_files, test_files, analysis
                )
            
            # Create split statistics
            split_stats = self._create_split_stats(train_files, dev_files, test_files, analysis)
            
            # Save split information
            self._save_split_info(train_files, dev_files, test_files, split_stats)
            
            return SplitResult(
                train_files=[f["id"] for f in train_files],
                dev_files=[f["id"] for f in dev_files],
                test_files=[f["id"] for f in test_files],
                split_stats=split_stats,
                success=True,
                message=f"Successfully split {total_files} files into train({len(train_files)})/dev({len(dev_files)})/test({len(test_files)})"
            )
            
        except Exception as e:
            return SplitResult([], [], [], {}, False, f"Error during splitting: {str(e)}")
    
    def _validate_split_ratios(self) -> bool:
        """Validate that split ratios sum to 1.0"""
        total = self.config.train_ratio + self.config.dev_ratio + self.config.test_ratio
        return abs(total - 1.0) < 0.001
    
    def _ensure_diverse_test_set(self, train_files: List[Dict], dev_files: List[Dict], 
                                test_files: List[Dict], analysis: Dict[str, Any]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Ensure test set contains diverse examples"""
        
        # Score files by diversity
        file_scores = []
        for file_info in train_files + dev_files + test_files:
            file_id = file_info["id"]
            diversity = analysis["file_diversity"][file_id]
            score = diversity["complexity_score"]
            file_scores.append((file_id, score, file_info))
        
        # Sort by diversity score (descending)
        file_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Select most diverse files for test set
        diverse_test_files = []
        remaining_files = []
        
        for file_id, score, file_info in file_scores:
            if len(diverse_test_files) < len(test_files):
                diverse_test_files.append(file_info)
            else:
                remaining_files.append(file_info)
        
        # Redistribute remaining files
        new_train_size = len(train_files)
        new_dev_size = len(dev_files)
        
        new_train_files = remaining_files[:new_train_size]
        new_dev_files = remaining_files[new_train_size:new_train_size + new_dev_size]
        
        return new_train_files, new_dev_files, diverse_test_files
    
    def _create_split_stats(self, train_files: List[Dict], dev_files: List[Dict], 
                           test_files: List[Dict], analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Create statistics about the split"""
        stats = {
            "split_counts": {
                "train": len(train_files),
                "dev": len(dev_files),
                "test": len(test_files),
                "total": len(train_files) + len(dev_files) + len(test_files)
            },
            "split_ratios": {
                "train": len(train_files) / (len(train_files) + len(dev_files) + len(test_files)),
                "dev": len(dev_files) / (len(train_files) + len(dev_files) + len(test_files)),
                "test": len(test_files) / (len(train_files) + len(dev_files) + len(test_files))
            },
            "diversity_stats": {
                "train": self._calculate_set_diversity(train_files, analysis),
                "dev": self._calculate_set_diversity(dev_files, analysis),
                "test": self._calculate_set_diversity(test_files, analysis)
            }
        }
        
        return stats
    
    def _calculate_set_diversity(self, files: List[Dict], analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate diversity statistics for a set of files"""
        if not files:
            return {"providers": 0, "units": 0, "flags": 0, "avg_complexity": 0}
        
        all_providers = set()
        all_units = set()
        all_flags = set()
        complexity_scores = []
        
        for file_info in files:
            file_id = file_info["id"]
            diversity = analysis["file_diversity"][file_id]
            
            all_providers.update(diversity["providers"])
            all_units.update(diversity["units"])
            all_flags.update(diversity["flags"])
            complexity_scores.append(diversity["complexity_score"])
        
        return {
            "providers": len(all_providers),
            "units": len(all_units),
            "flags": len(all_flags),
            "avg_complexity": sum(complexity_scores) / len(complexity_scores) if complexity_scores else 0
        }
    
    def _save_split_info(self, train_files: List[Dict], dev_files: List[Dict], 
                         test_files: List[Dict], split_stats: Dict[str, Any]):
        """Save split information to files"""
        
        # Create dataset directory
        os.makedirs(self.dataset_folder, exist_ok=True)
        
        # Save split configuration
        split_config = {
            "train_ratio": self.config.train_ratio,
            "dev_ratio": self.config.dev_ratio,
            "test_ratio": self.config.test_ratio,
            "random_seed": self.config.random_seed,
            "ensure_diverse_test": self.config.ensure_diverse_test,
            "min_test_samples": self.config.min_test_samples
        }
        
        with open(os.path.join(self.dataset_folder, "split_config.json"), 'w') as f:
            json.dump(split_config, f, indent=2)
        
        # Save split statistics
        with open(os.path.join(self.dataset_folder, "split_stats.json"), 'w') as f:
            json.dump(split_stats, f, indent=2)
        
        # Save file lists
        splits = {
            "train": [f["id"] for f in train_files],
            "dev": [f["id"] for f in dev_files],
            "test": [f["id"] for f in test_files]
        }
        
        with open(os.path.join(self.dataset_folder, "splits.json"), 'w') as f:
            json.dump(splits, f, indent=2)
        
        # Copy files to split directories
        self._copy_files_to_splits(train_files, dev_files, test_files)
    
    def _copy_files_to_splits(self, train_files: List[Dict], dev_files: List[Dict], test_files: List[Dict]):
        """Copy files to train/dev/test directories"""
        
        for split_name, files in [("train", train_files), ("dev", dev_files), ("test", test_files)]:
            split_dir = os.path.join(self.dataset_folder, split_name)
            os.makedirs(split_dir, exist_ok=True)
            
            for file_info in files:
                # Copy input file
                src_input = file_info["input_path"]
                dst_input = os.path.join(split_dir, f"{file_info['id']}_input.txt")
                shutil.copy2(src_input, dst_input)
                
                # Copy output file
                src_output = file_info["output_path"]
                dst_output = os.path.join(split_dir, f"{file_info['id']}_output.txt")
                shutil.copy2(src_output, dst_output)
    
    def _get_training_files(self) -> List[Dict[str, str]]:
        """Get all training files (ORU, RAD, ADT)"""
        files = []
        
        if not os.path.exists(self.training_data_folder):
            return files
        
        # Find all ORU_*.hl7 files (Lab reports)
        for filename in os.listdir(self.training_data_folder):
            if filename.startswith("ORU_") and filename.endswith(".hl7"):
                file_id = filename.replace("ORU_", "").replace(".hl7", "")
                input_path = os.path.join(self.training_data_folder, filename)
                output_path = os.path.join("training_outputs", f"ORU_{file_id}.json")
                
                if os.path.exists(output_path):
                    files.append({
                        "id": f"ORU_{file_id}",
                        "input_path": input_path,
                        "output_path": output_path
                    })
        
        # Find all RAD_*.hl7 files (Radiology reports)
        for filename in os.listdir(self.training_data_folder):
            if filename.startswith("RAD_") and filename.endswith(".hl7"):
                file_id = filename.replace("RAD_", "").replace(".hl7", "")
                input_path = os.path.join(self.training_data_folder, filename)
                output_path = os.path.join("training_outputs", f"RAD_{file_id}.json")
                
                if os.path.exists(output_path):
                    files.append({
                        "id": f"RAD_{file_id}",
                        "input_path": input_path,
                        "output_path": output_path
                    })
        
        # Find all ADT_*.hl7 files (ADT events)
        for filename in os.listdir(self.training_data_folder):
            if filename.startswith("ADT_") and filename.endswith(".hl7"):
                file_id = filename.replace("ADT_", "").replace(".hl7", "")
                input_path = os.path.join(self.training_data_folder, filename)
                output_path = os.path.join("training_outputs", f"ADT_{file_id}.json")
                
                if os.path.exists(output_path):
                    files.append({
                        "id": f"ADT_{file_id}",
                        "input_path": input_path,
                        "output_path": output_path
                    })
        
        # Sort by file ID (handles both numeric and prefixed IDs)
        def sort_key(x):
            id_str = x["id"]
            # Extract numeric part for sorting
            if '_' in id_str:
                prefix, num = id_str.rsplit('_', 1)
                try:
                    return (prefix, int(num))
                except ValueError:
                    return (prefix, num)
            return id_str
        
        return sorted(files, key=sort_key)

def test_data_splitter():
    """Test the data splitter functionality"""
    print("=== Data Splitter Test ===")
    print()
    
    # Create splitter with custom config
    config = SplitConfig(
        train_ratio=0.7,
        dev_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        ensure_diverse_test=True,
        min_test_samples=5
    )
    
    splitter = DataSplitter(config)
    
    # Analyze training data
    print("Analyzing training data...")
    analysis = splitter.analyze_training_data()
    
    print(f"Total files found: {analysis['total_files']}")
    print(f"Files with flags: {analysis['has_flags']}")
    print(f"Files with units: {analysis['has_units']}")
    print(f"Different providers: {len(analysis['different_providers'])}")
    print(f"Different units: {len(analysis['different_units'])}")
    print(f"Different flags: {len(analysis['different_flags'])}")
    print()
    
    # Split data
    print("Splitting data...")
    result = splitter.split_data(analysis)
    
    if result.success:
        print(f"Split successful: {result.message}")
        print(f"Train files: {len(result.train_files)}")
        print(f"Dev files: {len(result.dev_files)}")
        print(f"Test files: {len(result.test_files)}")
        print()
        
        print("Split statistics:")
        print(json.dumps(result.split_stats, indent=2))
    else:
        print(f"Split failed: {result.message}")

if __name__ == "__main__":
    test_data_splitter()
