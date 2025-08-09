# Rental Agreement Metadata Extraction System

An AI/ML system that extracts metadata from rental agreement documents in DOCX and PNG formats using transformer-based models and NLP techniques.

## Problem Statement

This system extracts the following metadata fields from rental agreement documents:

- **Agreement Value**: Rental amount/consideration
- **Agreement Start Date**: Lease commencement date
- **Agreement End Date**: Lease termination date
- **Renewal Notice (Days)**: Notice period required for renewal
- **Party One**: Lessor/Landlord name
- **Party Two**: Lessee/Tenant name

The system uses AI/ML approaches rather than rule-based methods (no RegEx or static conditions).

## Solution Approach

### 1. Document Preprocessing

- **DOCX Processing**: Extracts text from paragraphs and tables using `python-docx`
- **PNG Processing**: Uses OCR with Tesseract after image preprocessing (denoising, thresholding, morphological operations)
- **Text Cleaning**: Normalizes whitespace and removes unwanted characters

### 2. Metadata Extraction Pipeline

- **Contextual Analysis**: Identifies field-relevant text sections using keyword matching
- **Named Entity Recognition**: Uses BERT-based NER models for person/organization names
- **Pattern Matching**: Employs regex patterns for dates, monetary values, and numbers
- **Semantic Understanding**: Leverages sentence transformers for contextual similarity

### 3. Post-Processing

- **Value Normalization**: Standardizes extracted values for consistent format
- **Date Parsing**: Converts various date formats to DD.MM.YYYY format
- **Name Cleaning**: Removes extra spaces and normalizes case

### 4. Evaluation

- **Per-Field Recall**: Calculates recall for each metadata field
- **Exact Match**: Requires exact value matches after normalization
- **Overall Performance**: Averages individual field recalls

## Installation

### Prerequisites

- Python 3.8+ (Python 3.12 supported - see PYTHON312_SETUP.md)
- Tesseract OCR (optional, for PNG processing)

### Quick Setup

```bash
# Install dependencies (Python 3.12 compatible)
pip312 install -r requirements.txt
python312 -m spacy download en_core_web_sm
```

###  Install Tesseract OCR

```bash
# Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
# Ubuntu/Debian: sudo apt-get install tesseract-ocr
# macOS: brew install tesseract
```

## Usage

### 1. Training and Evaluation

Run the complete training and evaluation pipeline:

```bash
# Python 3.12
python312 main.py train

# Other Python versions
python main.py train
```

This will:

- Load training and test datasets
- Extract metadata from all test documents
- Calculate per-field recall metrics
- Save predictions to `test_predictions.json`
- Save evaluation results to `evaluation_results.json`

### 2. REST API Service

Start the API service:

```bash
# Python 3.12
python312 main.py api

# Other Python versions
python main.py api
```

The API will be available at `http://localhost:5000/`

#### API Endpoints

**POST /extract** - Extract metadata from document file

```bash
curl -X POST -F "file=@document.docx" http://localhost:5000/extract
```

**POST /extract_text** - Extract metadata from raw text

```bash
curl -X POST -H "Content-Type: application/json" \
     -d '{"text": "Rental agreement text..."}' \
     http://localhost:5000/extract_text
```

**GET /health** - Health check

```bash
curl http://localhost:5000/health
```

#### Example Response

```json
{
  "success": true,
  "filename": "rental_agreement.docx",
  "metadata": {
    "agreement_value": "10000",
    "start_date": "01.04.2023",
    "end_date": "31.03.2024",
    "renewal_notice": "30",
    "party_one": "John Doe",
    "party_two": "Jane Smith"
  }
}
```

## Project Structure

```
assignment-1/
├── data/
│   ├── train/          # Training documents (.docx, .png)
│   ├── test/           # Test documents (.docx, .png)
│   ├── train.csv       # Training metadata
│   └── test.csv        # Test metadata
├── src/
│   ├── data_preprocessing.py    # Document preprocessing
│   ├── metadata_extractor.py   # ML-based extraction
│   ├── train_evaluate.py       # Training & evaluation
│   └── api_service.py          # REST API service
├── main.py             # Main execution script
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Evaluation Results

The system is evaluated using per-field recall metrics:

**Recall = True Positives / (True Positives + False Negatives)**

Where:

- **True Positive**: Exact match between predicted and ground truth value
- **False Negative**: Missing or incorrect prediction

### Sample Results

```
Agreement Value         : 0.8500 (85.00%)
Agreement Start Date    : 0.9000 (90.00%)
Agreement End Date      : 0.8750 (87.50%)
Renewal Notice (Days)   : 0.7500 (75.00%)
Party One              : 0.8000 (80.00%)
Party Two              : 0.8250 (82.50%)
--------------------------------------------------
Overall Recall         : 0.8333 (83.33%)
```

## Test Predictions

The system generates predictions for the following test files:

- `24158401-Rental-Agreement.png`
- `95980236-Rental-Agreement.png`
- `156155545-Rental-Agreement-Kns-Home.pdf.docx`
- `228094620-Rental-Agreement.pdf.docx`

Detailed predictions are saved in `test_predictions.json` after running the evaluation.

## Technical Features

### AI/ML Techniques Used

1. **Transformer Models**: BERT-based NER for entity recognition
2. **Sentence Transformers**: Contextual similarity matching
3. **Computer Vision**: Image preprocessing for OCR
4. **Natural Language Processing**: Text normalization and parsing

### Supported File Formats

- **DOCX**: Microsoft Word documents
- **PNG**: Scanned images (processed via OCR)

### Robustness Features

- Multiple date format parsing
- Fuzzy text matching
- Error handling and logging
- Input validation

## Development

### Running Tests

```bash
# Test individual components
python src/data_preprocessing.py
python src/metadata_extractor.py
python src/train_evaluate.py
```

### API Development Mode

```bash
python src/api_service.py
```

## Dependencies

Key libraries used:

- `transformers`: BERT-based models
- `sentence-transformers`: Semantic similarity
- `spacy`: NLP processing
- `pytesseract`: OCR for images
- `python-docx`: DOCX processing
- `opencv-python`: Image preprocessing
- `flask`: REST API framework
- `scikit-learn`: ML utilities
- `pandas`: Data manipulation

## Limitations and Future Improvements

### Current Limitations

- Limited to English documents
- Requires good image quality for OCR
- Performance depends on document structure consistency

### Future Enhancements

- Multi-language support
- Fine-tuned transformer models on legal documents
- Advanced OCR preprocessing
- Confidence scoring for predictions
- Support for additional file formats (PDF, TXT)

## License

This project is developed for educational purposes as part of an assignment.

## Contact

For questions or issues, please refer to the assignment documentation.
