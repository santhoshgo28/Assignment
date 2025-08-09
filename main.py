"""
Main execution script for the Rental Agreement Metadata Extraction System.
"""

import os
import sys
import argparse
import logging

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from train_evaluate import MetadataExtractionPipeline
from api_service import create_app

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_training():
    """Run the training and evaluation pipeline."""
    logger.info("Starting training and evaluation...")
    
    pipeline = MetadataExtractionPipeline()
    results, predictions = pipeline.train_and_evaluate()
    
    logger.info("Training and evaluation completed successfully!")
    return results, predictions

def run_api():
    """Run the API service."""
    logger.info("Starting API service...")
    
    app = create_app()
    logger.info("API service available at: http://localhost:5000/")
    app.run(debug=False, host='0.0.0.0', port=5000)

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Rental Agreement Metadata Extraction System"
    )
    
    parser.add_argument(
        'mode',
        choices=['train', 'api'],
        help='Mode to run: train (training and evaluation) or api (REST API service)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='Port for API service (default: 5000)'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        run_training()
    elif args.mode == 'api':
        run_api()

if __name__ == "__main__":
    main()
