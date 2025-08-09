# Python 3.12 Setup Guide

This guide provides the working setup instructions for Python 3.12 with the Rental Agreement Metadata Extraction System.

## Quick Setup (Working Solution)

### 1. Upgrade pip and setuptools

```bash
pip312 install --upgrade pip setuptools wheel
```

### 2. Install Python packages

```bash
pip312 install -r requirements.txt
```

### 3. Download spaCy model

```bash
python312 -m spacy download en_core_web_sm
```

### 4. Run the system

```bash
# Training and evaluation
python312 main.py train

# API service
python312 main.py api
```

## What's Working

✅ **All core functionality working with Python 3.12**

- Document processing (DOCX files)
- AI/ML metadata extraction
- Per-field recall evaluation
- RESTful API service
- Web interface at http://localhost:5000/

✅ **Files processed successfully:**

- Training: 9 documents loaded
- Test: 4 documents loaded (2 DOCX + 2 PNG)

## Optional: Tesseract OCR for PNG files

For PNG file processing, install Tesseract OCR:

- Download: https://github.com/UB-Mannheim/tesseract/wiki
- Note: System works fine without it using DOCX files only

## Troubleshooting

### If installation fails:

```bash
# Try individual packages
pip312 install pandas numpy scikit-learn flask python-docx spacy

# Then install ML packages
pip312 install transformers sentence-transformers

# Download spaCy model
python312 -m spacy download en_core_web_sm
```

### If regex errors occur:

The system automatically handles Python 3.12 regex compatibility issues.

## Verification

Test the system:

```bash
python312 test_system.py
```

Expected output:

- ✓ All tests passed! System is ready to use.

## API Usage

Once running, visit http://localhost:5000/ for:

- Interactive web interface
- API documentation
- File upload form
- Example usage

The system is fully functional and ready for use!
