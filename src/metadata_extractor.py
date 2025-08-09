"""
System for extracting information from rental agreements.
Uses machine learning and natural language processing to find specific details.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import spacy
from dateutil import parser
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class MetadataExtractor:
    """
    System for extracting information from rental agreement documents.
    Uses machine learning and natural language processing techniques.
    """
    
    def __init__(self):
        # Load a model that can understand sentence meanings
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Set up a model to find names in text
        try:
            self.ner_pipeline = pipeline(
                "ner", 
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                aggregation_strategy="simple"
            )
        except Exception as e:
            logger.warning(f"Could not load name recognition model: {e}")
            self.ner_pipeline = None
        
        # Load a language processing model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            logger.warning(f"Could not load language model: {e}")
            self.nlp = None
        
        # Define what words to look for when finding each type of information
        self.field_keywords = {
            'agreement_value': [
                'rent', 'rental', 'amount', 'sum', 'rupees', 'rs', 'inr', 'payment',
                'monthly', 'per month', 'consideration', 'lease amount'
            ],
            'start_date': [
                'start date', 'commencement', 'from', 'beginning', 'effective from',
                'lease period', 'term starts', 'commence'
            ],
            'end_date': [
                'end date', 'expiry', 'until', 'termination', 'expires', 'lease ends',
                'term ends', 'period ends'
            ],
            'renewal_notice': [
                'notice', 'renewal', 'days', 'prior notice', 'advance notice',
                'notification', 'days notice', 'month notice'
            ],
            'party_one': [
                'lessor', 'landlord', 'owner', 'first party', 'party of the first part'
            ],
            'party_two': [
                'lessee', 'tenant', 'second party', 'party of the second part'
            ]
        }
    
    def extract_monetary_values(self, text: str) -> List[str]:
        """Find money amounts in the text."""
        # Different ways money amounts might be written
        patterns = [
            r'Rs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'INR\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'₹\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rupees|rs|inr)',
            r'sum of\s*(?:rs\.?|rupees)?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'amount of\s*(?:rs\.?|rupees)?\s*(\d+(?:,\d+)*(?:\.\d+)?)'
        ]
        
        values = []
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                value = match.group(1).replace(',', '')
                values.append(value)
        
        return values
    
    def extract_dates(self, text: str) -> List[str]:
        """Find dates in the text using different date formats."""
        # Common ways dates might be written
        date_patterns = [
            r'\b(\d{1,2}[./]\d{1,2}[./]\d{2,4})\b',
            r'\b(\d{1,2}[-]\d{1,2}[-]\d{2,4})\b',
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b',
            r'\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b'
        ]
        
        dates = []
        for pattern in date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                dates.append(match.group(1))
        
        return dates
    
    def extract_names(self, text: str) -> List[str]:
        """Extract person/organization names using NER and patterns."""
        names = []
        
        # Use NER if available
        if self.ner_pipeline:
            try:
                entities = self.ner_pipeline(text)
                for entity in entities:
                    if entity['entity_group'] in ['PER', 'ORG'] and entity['score'] > 0.7:
                        names.append(entity['word'])
            except Exception as e:
                logger.warning(f"NER extraction failed: {e}")
        
        # Pattern-based name extraction
        name_patterns = [
            r'Mr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'Mrs\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})',
            r'([A-Z]+(?:\s+[A-Z]+)*\s+(?:Private|Pvt|Ltd|Limited|Inc|Corporation))',
        ]
        
        for pattern in name_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                names.append(match.group(1))
        
        return list(set(names))  # Remove duplicates
    
    def extract_numbers(self, text: str) -> List[str]:
        """Extract standalone numbers (for renewal notice days)."""
        pattern = r'\b(\d+)\s*(?:days?|day)\b'
        matches = re.finditer(pattern, text, re.IGNORECASE)
        return [match.group(1) for match in matches]
    
    def find_field_context(self, text: str, field_type: str, window_size: int = 50) -> List[str]:
        """Find text context around field keywords."""
        keywords = self.field_keywords.get(field_type, [])
        contexts = []
        
        for keyword in keywords:
            pattern = re.compile(rf'\b{re.escape(keyword)}\b', re.IGNORECASE)
            for match in pattern.finditer(text):
                start = max(0, match.start() - window_size)
                end = min(len(text), match.end() + window_size)
                context = text[start:end]
                contexts.append(context)
        
        return contexts
    
    def extract_field_using_context(self, text: str, field_type: str) -> Optional[str]:
        """Extract field value using contextual analysis."""
        contexts = self.find_field_context(text, field_type)
        
        if not contexts:
            return None
        
        if field_type == 'agreement_value':
            for context in contexts:
                values = self.extract_monetary_values(context)
                if values:
                    return values[0]  # Return first found value
        
        elif field_type in ['start_date', 'end_date']:
            for context in contexts:
                dates = self.extract_dates(context)
                if dates:
                    return dates[0]  # Return first found date
        
        elif field_type == 'renewal_notice':
            for context in contexts:
                numbers = self.extract_numbers(context)
                if numbers:
                    return numbers[0]
        
        elif field_type in ['party_one', 'party_two']:
            for context in contexts:
                names = self.extract_names(context)
                if names:
                    return names[0]
        
        return None
    
    def extract_metadata(self, text: str) -> Dict[str, str]:
        """Extract all metadata fields from document text."""
        metadata = {}
        
        # Extract each field
        fields = ['agreement_value', 'start_date', 'end_date', 'renewal_notice', 'party_one', 'party_two']
        
        for field in fields:
            value = self.extract_field_using_context(text, field)
            metadata[field] = value if value else ""
        
        # Post-process extracted values
        metadata = self.post_process_metadata(metadata, text)
        
        return metadata
    
    def post_process_metadata(self, metadata: Dict[str, str], text: str) -> Dict[str, str]:
        """Post-process extracted metadata for better accuracy."""
        
        # Clean agreement value
        if metadata['agreement_value']:
            # Remove commas and ensure it's a number
            value = re.sub(r'[^\d.]', '', metadata['agreement_value'])
            metadata['agreement_value'] = value
        
        # Standardize dates
        for date_field in ['start_date', 'end_date']:
            if metadata[date_field]:
                try:
                    # Try to parse and standardize date format
                    parsed_date = parser.parse(metadata[date_field], fuzzy=True)
                    metadata[date_field] = parsed_date.strftime('%d.%m.%Y')
                except:
                    # Keep original if parsing fails
                    pass
        
        # Clean renewal notice (ensure it's just a number)
        if metadata['renewal_notice']:
            numbers = re.findall(r'\d+', metadata['renewal_notice'])
            if numbers:
                metadata['renewal_notice'] = numbers[0]
        
        # Clean party names
        for party_field in ['party_one', 'party_two']:
            if metadata[party_field]:
                # Remove extra spaces and clean up
                name = re.sub(r'\s+', ' ', metadata[party_field]).strip()
                metadata[party_field] = name
        
        return metadata
    
    def extract_from_document_file(self, file_path: str) -> Dict[str, str]:
        """Extract metadata from a single document file."""
        text = self.extract_text_from_document(file_path)
        if not text:
            logger.error(f"Could not extract text from {file_path}")
            return {}
        
        return self.extract_metadata(text)

def main():
    """Test the metadata extraction."""
    import os
    from data_preprocessing import DocumentPreprocessor
    
    preprocessor = DocumentPreprocessor()
    extractor = MetadataExtractor()
    
    # Test on a sample document
    test_file = "data/train/6683127-House-Rental-Contract-GERALDINE-GALINATO-v2-Page-1.docx"
    if os.path.exists(test_file):
        text = preprocessor.extract_text_from_document(test_file)
        metadata = extractor.extract_metadata(text)
        print("Extracted metadata:")
        for key, value in metadata.items():
            print(f"{key}: {value}")

if __name__ == "__main__":
    main()
