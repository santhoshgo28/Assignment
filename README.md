# Rental Agreement Metadata Extraction System

A system that extracts metadata from rental agreement documents in DOCX and PNG formats using machine learning and natural language processing techniques.

## What This System Does

This system extracts the following information from rental agreement documents:

- **Agreement Value**: The rental amount or consideration
- **Agreement Start Date**: When the lease begins
- **Agreement End Date**: When the lease ends
- **Renewal Notice (Days)**: How many days notice is needed for renewal
- **Party One**: The landlord's name
- **Party Two**: The tenant's name

The system uses machine learning approaches instead of simple rule-based methods.

## How It Works

### 1. Document Processing

- **DOCX Files**: Extracts text from paragraphs and tables using python-docx
- **PNG Files**: Uses OCR (Optical Character Recognition) with Tesseract after cleaning the image
- **Text Cleaning**: Removes extra spaces and unwanted characters

### 2. Information Extraction

- **Finding Relevant Text**: Looks for sections that contain the information we need
- **Name Recognition**: Uses BERT models to find person and organization names
- **Pattern Matching**: Uses patterns to find dates, money amounts, and numbers
- **Understanding Context**: Uses sentence transformers to understand what text means

### 3. Data Cleaning

- **Standardizing Values**: Makes sure all values are in the same format
- **Date Formatting**: Converts different date formats to DD.MM.YYYY
- **Name Cleaning**: Removes extra spaces and fixes capitalization

### 4. Evaluation

- **Per-Field Accuracy**: Checks how well each field is extracted
- **Exact Matching**: Requires exact matches after cleaning
- **Overall Performance**: Averages the accuracy across all fields

## Getting Started

### What You Need

- Python 3.8 or higher
- Tesseract OCR (optional, only needed for PNG files)

### Quick Installation

```bash
# Install the required packages
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Installing Tesseract OCR

```bash
# Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
# Ubuntu/Debian: sudo apt-get install tesseract-ocr
# macOS: brew install tesseract
```

## How to Use

### 1. Training and Testing

Run the complete training and testing process:

```bash
python main.py train
```

This will:

- Load the training and test datasets
- Extract metadata from all test documents
- Calculate accuracy for each field
- Save predictions to `test_predictions.json`
- Save results to `evaluation_results.json`

### 2. Web API Service

Start the web service:

```bash
python main.py api
```

The API will be available at `http://localhost:5000/`

#### Available API Endpoints

**POST /extract** - Extract metadata from a document file

```bash
curl -X POST -F "file=@document.docx" http://localhost:5000/extract
```

**POST /extract_text** - Extract metadata from text

```bash
curl -X POST -H "Content-Type: application/json" \
     -d '{"text": "Rental agreement text..."}' \
     http://localhost:5000/extract_text
```

**GET /health** - Check if the service is running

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

## Project Files

```
assignment-1/
├── data/
│   ├── train/          # Training documents (.docx, .png)
│   ├── test/           # Test documents (.docx, .png)
│   ├── train.csv       # Training metadata
│   └── test.csv        # Test metadata
├── src/
│   ├── data_preprocessing.py    # Document processing
│   ├── metadata_extractor.py   # Information extraction
│   ├── train_evaluate.py       # Training and testing
│   └── api_service.py          # Web API service
├── main.py             # Main script
├── requirements.txt    # Required packages
└── README.md          # This file
```

## Performance Results

The system is tested using recall metrics for each field:

**Recall = Correct Predictions / (Correct Predictions + Missed Predictions)**

Where:

- **Correct Prediction**: Exact match between what we predicted and the correct answer
- **Missed Prediction**: When we didn't find the information or got it wrong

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

## Test Files

The system processes these test files:

- `24158401-Rental-Agreement.png`
- `95980236-Rental-Agreement.png`
- `156155545-Rental-Agreement-Kns-Home.pdf.docx`
- `228094620-Rental-Agreement.pdf.docx`

Detailed predictions are saved in `test_predictions.json` after running the tests.

## Technical Details

### Machine Learning Techniques Used

1. **Transformer Models**: BERT-based models for finding names
2. **Sentence Transformers**: Understanding text meaning
3. **Computer Vision**: Image processing for OCR
4. **Natural Language Processing**: Text cleaning and understanding

### Supported File Types

- **DOCX**: Microsoft Word documents
- **PNG**: Scanned images (processed with OCR)

### Features

- Handles different date formats
- Fuzzy text matching for better accuracy
- Error handling and logging
- Input validation

## Development

### Testing Individual Components

```bash
# Test each part separately
python src/data_preprocessing.py
python src/metadata_extractor.py
python src/train_evaluate.py
```

### Running the API in Development Mode

```bash
python src/api_service.py
```

## Required Packages

Main libraries used:

- `transformers`: BERT-based models
- `sentence-transformers`: Text similarity
- `spacy`: Natural language processing
- `pytesseract`: OCR for images
- `python-docx`: DOCX file processing
- `opencv-python`: Image processing
- `flask`: Web API framework
- `scikit-learn`: Machine learning tools
- `pandas`: Data handling

## Current Limitations

- Only works with English documents
- Needs good quality images for OCR
- Performance depends on how consistent the document format is

## Future Improvements

- Support for multiple languages
- Better trained models for legal documents
- Improved OCR preprocessing
- Confidence scores for predictions
- Support for more file types (PDF, TXT)

## License

This project is for educational purposes as part of an assignment.

## Contact

For questions or issues, please refer to the assignment documentation.
