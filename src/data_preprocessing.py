"""
Module for processing rental agreement documents.
This handles both DOCX and PNG file formats.
"""

import os
import pandas as pd
import numpy as np
from docx import Document
from PIL import Image
import pytesseract
import cv2
import re
from typing import Dict, List, Tuple, Optional
import logging

# Set up logging to show what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentPreprocessor:
    """
    Processes rental agreement documents to extract text.
    Works with both DOCX and PNG file formats.
    """
    
    def __init__(self):
        # List of file types we can handle
        self.supported_formats = ['.docx', '.png']
        
        # Tell pytesseract where to find the Tesseract program
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        
    def extract_text_from_docx(self, file_path: str) -> str:
        """Get text from a DOCX file."""
        try:
            # Open the Word document
            doc = Document(file_path)
            text = []
            
            # Get text from all paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text.strip())
            
            # Get text from all tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            text.append(cell.text.strip())
            
            # Join all text with newlines
            return '\n'.join(text)
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {e}")
            return ""
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Clean up an image to make OCR work better."""
        try:
            # Load the image
            img = cv2.imread(image_path)
            
            # Convert to black and white
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Remove noise from the image
            denoised = cv2.fastNlMeansDenoising(gray)
            
            # Make the text clearer by adjusting contrast
            thresh = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Clean up small dots and noise
            kernel = np.ones((1, 1), np.uint8)
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            return cleaned
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def extract_text_from_png(self, file_path: str) -> str:
        """Get text from a PNG image using OCR."""
        try:
            # Clean up the image first
            processed_img = self.preprocess_image(file_path)
            
            if processed_img is None:
                logger.error(f"Failed to preprocess image: {file_path}")
                return ""
            
            # Set up OCR settings for better text recognition
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,/:()-& '
            
            # Extract text from the image
            text = pytesseract.image_to_string(processed_img, config=custom_config)
            
            if not text.strip():
                logger.warning(f"No text extracted from PNG file: {file_path}")
                return ""
            
            return text.strip()
        except Exception as e:
            if "tesseract is not installed" in str(e).lower():
                logger.error(f"Tesseract OCR not installed. Cannot process PNG file: {file_path}")
                logger.error("To install Tesseract OCR:")
                logger.error("  Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
                logger.error("  Ubuntu/Debian: sudo apt-get install tesseract-ocr")
                logger.error("  macOS: brew install tesseract")
                return ""
            elif "tesseract" in str(e).lower():
                logger.error(f"Tesseract OCR error for PNG file {file_path}: {e}")
                logger.error("Please ensure Tesseract is properly installed and in PATH")
                return ""
            else:
                logger.error(f"Error extracting text from PNG {file_path}: {e}")
                return ""
    
    def extract_text_from_document(self, file_path: str) -> str:
        """Extract text from document based on file extension."""
        # Handle .pdf.docx files by checking if the file ends with .docx
        if file_path.lower().endswith('.docx'):
            return self.extract_text_from_docx(file_path)
        elif file_path.lower().endswith('.png'):
            return self.extract_text_from_png(file_path)
        else:
            file_ext = os.path.splitext(file_path)[1].lower()
            logger.warning(f"Unsupported file format: {file_ext}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep important punctuation
        # Fixed regex: moved hyphen to end to avoid character range issues
        text = re.sub(r'[^\w\s.,:/()&-]', '', text)
        
        return text.strip()
    
    def load_dataset(self, csv_path: str, data_dir: str) -> List[Dict]:
        """Load dataset with extracted text from documents."""
        df = pd.read_csv(csv_path)
        dataset = []
        
        for _, row in df.iterrows():
            file_name = row['File Name']
            
            # Try different file extensions
            file_found = False
            extracted_text = ""
            
            # Extended list to handle .pdf.docx files
            for ext in ['.docx', '.pdf.docx', '.png']:
                file_path = os.path.join(data_dir, f"{file_name}{ext}")
                if os.path.exists(file_path):
                    extracted_text = self.extract_text_from_document(file_path)
                    extracted_text = self.clean_text(extracted_text)
                    file_found = True
                    break
            
            if not file_found:
                logger.warning(f"File not found: {file_name}")
                continue
            
            # Create data entry
            data_entry = {
                'file_name': file_name,
                'text': extracted_text,
                'agreement_value': row.get('Aggrement Value', ''),
                'start_date': row.get('Aggrement Start Date', ''),
                'end_date': row.get('Aggrement End Date', ''),
                'renewal_notice': row.get('Renewal Notice (Days)', ''),
                'party_one': row.get('Party One', ''),
                'party_two': row.get('Party Two', '')
            }
            
            dataset.append(data_entry)
        
        logger.info(f"Loaded {len(dataset)} documents from {csv_path}")
        return dataset

def main():
    """Test the preprocessing pipeline."""
    preprocessor = DocumentPreprocessor()
    
    # Load training data
    train_data = preprocessor.load_dataset('data/train.csv', 'data/train')
    
    # Load test data
    test_data = preprocessor.load_dataset('data/test.csv', 'data/test')
    
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Show sample
    if train_data:
        sample = train_data[0]
        print(f"\nSample document: {sample['file_name']}")
        print(f"Text preview: {sample['text'][:200]}...")
        print(f"Agreement Value: {sample['agreement_value']}")
        print(f"Start Date: {sample['start_date']}")

if __name__ == "__main__":
    main()
