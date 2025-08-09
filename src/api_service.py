"""
Web API service for the information extraction system.
Provides web endpoints to upload documents and extract information.
"""

import os
import sys
import tempfile
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging
from data_preprocessing import DocumentPreprocessor
from metadata_extractor import MetadataExtractor

# Set up logging to show what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create the web application
app = Flask(__name__)
CORS(app)

# Settings for the web app
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'docx', 'png'}

# Set up the components we need
preprocessor = DocumentPreprocessor()
extractor = MetadataExtractor()

def allowed_file(filename):
    """Check if the file type is supported."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    """Show the main page with API information."""
    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Rental Agreement Information Extraction API</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 800px; margin: 0 auto; }
            .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .method { background: #007bff; color: white; padding: 5px 10px; border-radius: 3px; }
            .response { background: #e9ecef; padding: 10px; border-radius: 3px; margin-top: 10px; }
            pre { background: #f8f9fa; padding: 10px; border-radius: 3px; overflow-x: auto; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Rental Agreement Information Extraction API</h1>
            <p>This API extracts information from rental agreement documents using machine learning.</p>
            
            <h2>Available Endpoints</h2>
            
            <div class="endpoint">
                <h3><span class="method">POST</span> /extract</h3>
                <p>Extract information from a document file (DOCX or PNG)</p>
                <p><strong>Parameters:</strong></p>
                <ul>
                    <li><code>file</code> - Document file (multipart/form-data)</li>
                </ul>
                <p><strong>Response:</strong></p>
                <div class="response">
                    <pre>{
  "success": true,
  "filename": "document.docx",
  "metadata": {
    "agreement_value": "10000",
    "start_date": "01.04.2023",
    "end_date": "31.03.2024",
    "renewal_notice": "30",
    "party_one": "John Doe",
    "party_two": "Jane Smith"
  }
}</pre>
                </div>
            </div>
            
            <div class="endpoint">
                <h3><span class="method">POST</span> /extract_text</h3>
                <p>Extract information from text</p>
                <p><strong>Parameters:</strong></p>
                <ul>
                    <li><code>text</code> - Document text (JSON)</li>
                </ul>
                <p><strong>Response:</strong></p>
                <div class="response">
                    <pre>{
  "success": true,
  "metadata": {
    "agreement_value": "10000",
    "start_date": "01.04.2023",
    "end_date": "31.03.2024",
    "renewal_notice": "30",
    "party_one": "John Doe",
    "party_two": "Jane Smith"
  }
}</pre>
                </div>
            </div>
            
            <div class="endpoint">
                <h3><span class="method">GET</span> /health</h3>
                <p>Check API health status</p>
                <div class="response">
                    <pre>{"status": "healthy"}</pre>
                </div>
            </div>
            
            <h2>Supported Fields</h2>
            <ul>
                <li><strong>Agreement Value:</strong> Rental amount/consideration</li>
                <li><strong>Start Date:</strong> Lease commencement date</li>
                <li><strong>End Date:</strong> Lease termination date</li>
                <li><strong>Renewal Notice:</strong> Notice period in days</li>
                <li><strong>Party One:</strong> Lessor/Landlord name</li>
                <li><strong>Party Two:</strong> Lessee/Tenant name</li>
            </ul>
            
            <h2>File Upload Form</h2>
            <form action="/extract" method="post" enctype="multipart/form-data">
                <p>
                    <input type="file" name="file" accept=".docx,.png" required>
                    <input type="submit" value="Extract Metadata">
                </p>
            </form>
        </div>
    </body>
    </html>
    """
    return render_template_string(html_template)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "healthy"})

@app.route('/extract', methods=['POST'])
def extract_metadata():
    """Extract metadata from uploaded document."""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "No file uploaded"
            }), 400
        
        file = request.files['file']
        
        # Check if file was selected
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "No file selected"
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": f"File type not supported. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400
        
        # Save file temporarily
        # Handle full paths by extracting just the filename
        original_filename = file.filename
        filename = os.path.basename(original_filename)  # Extract just filename from path
        filename = secure_filename(filename)  # Secure the filename
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as temp_file:
            file.save(temp_file.name)
            temp_path = temp_file.name
        
        try:
            # Extract text from document
            text = preprocessor.extract_text_from_document(temp_path)
            
            if not text:
                # Check if it's a PNG file and provide specific error message
                if filename.lower().endswith('.png'):
                    return jsonify({
                        "success": False,
                        "error": "Could not extract text from PNG image. Please ensure Tesseract OCR is installed. For Windows, download from: https://github.com/UB-Mannheim/tesseract/wiki"
                    }), 500
                else:
                    return jsonify({
                        "success": False,
                        "error": "Could not extract text from document"
                    }), 500
            
            # Clean text
            text = preprocessor.clean_text(text)
            
            # Extract metadata
            metadata = extractor.extract_metadata(text)
            
            return jsonify({
                "success": True,
                "filename": filename,
                "metadata": metadata
            })
        
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Could not delete temporary file: {e}")
    
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        return jsonify({
            "success": False,
            "error": "Internal server error"
        }), 500

@app.route('/extract_text', methods=['POST'])
def extract_metadata_from_text():
    """Extract metadata from raw text."""
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                "success": False,
                "error": "No text provided"
            }), 400
        
        text = data['text']
        
        if not text.strip():
            return jsonify({
                "success": False,
                "error": "Empty text provided"
            }), 400
        
        # Clean text
        text = preprocessor.clean_text(text)
        
        # Extract metadata
        metadata = extractor.extract_metadata(text)
        
        return jsonify({
            "success": True,
            "metadata": metadata
        })
    
    except Exception as e:
        logger.error(f"Error processing text request: {e}")
        return jsonify({
            "success": False,
            "error": "Internal server error"
        }), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({
        "success": False,
        "error": "File too large. Maximum size is 16MB."
    }), 413

@app.errorhandler(404)
def not_found(e):
    """Handle not found error."""
    return jsonify({
        "success": False,
        "error": "Endpoint not found"
    }), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error."""
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500

def create_app():
    """Application factory."""
    return app

if __name__ == '__main__':
    # Run the development server
    logger.info("Starting Rental Agreement Information Extraction API...")
    logger.info("API documentation available at: http://localhost:5000/")
    app.run(debug=True, host='0.0.0.0', port=5000)
