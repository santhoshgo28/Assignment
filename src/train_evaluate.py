"""
Script for training and testing the information extraction system.
Tests how well the system finds the required information.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
import json
from data_preprocessing import DocumentPreprocessor
from metadata_extractor import MetadataExtractor

# Set up logging to show what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MetadataEvaluator:
    """
    Tests how well the system extracts information from documents.
    """
    
    def __init__(self):
        # List of all the information fields we're looking for
        self.field_names = [
            'agreement_value', 'start_date', 'end_date', 
            'renewal_notice', 'party_one', 'party_two'
        ]
    
    def normalize_value(self, value: str, field_type: str) -> str:
        """Clean up values so we can compare them properly."""
        if pd.isna(value) or value == '':
            return ''
        
        value = str(value).strip()
        
        if field_type == 'agreement_value':
            # Remove commas and clean up money amounts
            value = value.replace(',', '').replace('.0', '')
            # Get just the number part
            import re
            numbers = re.findall(r'\d+', value)
            return numbers[0] if numbers else ''
        
        elif field_type in ['start_date', 'end_date']:
            # Make all dates look the same
            value = value.replace('/', '.').replace('-', '.')
            # Handle different date formats
            import re
            date_match = re.search(r'(\d{1,2})\.(\d{1,2})\.(\d{2,4})', value)
            if date_match:
                day, month, year = date_match.groups()
                if len(year) == 2:
                    year = '20' + year if int(year) < 50 else '19' + year
                return f"{day.zfill(2)}.{month.zfill(2)}.{year}"
            return value
        
        elif field_type == 'renewal_notice':
            # Get just the number of days
            import re
            numbers = re.findall(r'\d+', value)
            return numbers[0] if numbers else ''
        
        elif field_type in ['party_one', 'party_two']:
            # Clean up names - remove extra spaces
            import re
            value = re.sub(r'\s+', ' ', value).strip()
            return value.lower()  # Don't care about upper/lower case
        
        return value
    
    def calculate_field_recall(self, true_values: List[str], predicted_values: List[str], field_type: str) -> float:
        """Calculate how well we found the correct information for one field."""
        if len(true_values) != len(predicted_values):
            raise ValueError("True and predicted values must have same length")
        
        true_positive = 0
        total_true = 0
        
        for true_val, pred_val in zip(true_values, predicted_values):
            # Clean up both values for comparison
            true_normalized = self.normalize_value(true_val, field_type)
            pred_normalized = self.normalize_value(pred_val, field_type)
            
            # Skip empty true values
            if true_normalized == '':
                continue
            
            total_true += 1
            
            # Check if we got it right
            if true_normalized == pred_normalized:
                true_positive += 1
            else:
                logger.debug(f"Mismatch in {field_type}: true='{true_normalized}', pred='{pred_normalized}'")
        
        if total_true == 0:
            return 0.0
    
    def evaluate_predictions(self, true_data: List[Dict], predictions: List[Dict]) -> Dict[str, float]:
        """Evaluate predictions against ground truth."""
        results = {}
        
        # Organize data by field
        for field in self.field_names:
            true_values = []
            pred_values = []
            
            for i, (true_item, pred_item) in enumerate(zip(true_data, predictions)):
                true_val = true_item.get(field, '')
                pred_val = pred_item.get(field, '')
                
                true_values.append(true_val)
                pred_values.append(pred_val)
            
            # Calculate recall for this field
            recall = self.calculate_field_recall(true_values, pred_values, field)
            results[field] = recall
            
            logger.info(f"{field} recall: {recall:.4f}")
        
        # Calculate overall recall
        overall_recall = np.mean(list(results.values()))
        results['overall'] = overall_recall
        
        return results

class MetadataExtractionPipeline:
    """
    Complete pipeline for training and evaluating the metadata extraction system.
    """
    
    def __init__(self):
        self.preprocessor = DocumentPreprocessor()
        self.extractor = MetadataExtractor()
        self.evaluator = MetadataEvaluator()
    
    def load_and_preprocess_data(self, csv_path: str, data_dir: str) -> List[Dict]:
        """Load and preprocess data."""
        logger.info(f"Loading data from {csv_path}")
        return self.preprocessor.load_dataset(csv_path, data_dir)
    
    def extract_metadata_batch(self, data: List[Dict]) -> List[Dict]:
        """Extract metadata from a batch of documents."""
        predictions = []
        
        for i, item in enumerate(data):
            logger.info(f"Processing document {i+1}/{len(data)}: {item['file_name']}")
            
            # Extract metadata from text
            metadata = self.extractor.extract_metadata(item['text'])
            
            # Add file name for reference
            metadata['file_name'] = item['file_name']
            predictions.append(metadata)
        
        return predictions
    
    def train_and_evaluate(self):
        """Complete training and evaluation pipeline."""
        logger.info("Starting metadata extraction pipeline...")
        
        # Load training data
        train_data = self.load_and_preprocess_data('data/train.csv', 'data/train')
        logger.info(f"Loaded {len(train_data)} training documents")
        
        # Load test data
        test_data = self.load_and_preprocess_data('data/test.csv', 'data/test')
        logger.info(f"Loaded {len(test_data)} test documents")
        
        # Extract metadata from test data
        logger.info("Extracting metadata from test documents...")
        test_predictions = self.extract_metadata_batch(test_data)
        
        # Evaluate on test data
        logger.info("Evaluating predictions...")
        test_results = self.evaluator.evaluate_predictions(test_data, test_predictions)
        
        # Save predictions
        self.save_predictions(test_predictions, 'test_predictions.json')
        
        # Save results
        self.save_results(test_results, 'evaluation_results.json')
        
        # Print results
        self.print_results(test_results)
        
        return test_results, test_predictions
    
    def save_predictions(self, predictions: List[Dict], filename: str):
        """Save predictions to JSON file."""
        with open(filename, 'w') as f:
            json.dump(predictions, f, indent=2)
        logger.info(f"Predictions saved to {filename}")
    
    def save_results(self, results: Dict, filename: str):
        """Save evaluation results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {filename}")
    
    def print_results(self, results: Dict):
        """Print evaluation results."""
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        field_mapping = {
            'agreement_value': 'Agreement Value',
            'start_date': 'Agreement Start Date',
            'end_date': 'Agreement End Date',
            'renewal_notice': 'Renewal Notice (Days)',
            'party_one': 'Party One',
            'party_two': 'Party Two'
        }
        
        for field, recall in results.items():
            if field != 'overall':
                field_name = field_mapping.get(field, field)
                print(f"{field_name:25}: {recall:.4f} ({recall*100:.2f}%)")
        
        print("-" * 50)
        print(f"{'Overall Recall':25}: {results['overall']:.4f} ({results['overall']*100:.2f}%)")
        print("="*50)

def main():
    """Main execution function."""
    pipeline = MetadataExtractionPipeline()
    results, predictions = pipeline.train_and_evaluate()
    
    return results, predictions

if __name__ == "__main__":
    main()
