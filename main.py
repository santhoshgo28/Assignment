"""
Main script for the Rental Agreement Metadata Extraction System.
This is the entry point for running the system.
"""

import os
import sys
import argparse
import logging

# Add the src folder to Python's path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from train_evaluate import MetadataExtractionPipeline
from api_service import create_app

# Set up logging to show what the program is doing
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_training():
    """Run the training and testing process."""
    logger.info("Starting training and testing...")
    
    # Create the pipeline and run it
    pipeline = MetadataExtractionPipeline()
    results, predictions = pipeline.train_and_evaluate()
    
    logger.info("Training and testing completed successfully!")
    return results, predictions

def run_api():
    """Start the web API service."""
    logger.info("Starting web API service...")
    
    # Create and start the web app
    app = create_app()
    logger.info("Web API is now running at: http://localhost:5000/")
    app.run(debug=False, host='0.0.0.0', port=5000)

def main():
    """Main function that handles command line arguments."""
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(
        description="Rental Agreement Metadata Extraction System"
    )
    
    # Add the mode argument (train or api)
    parser.add_argument(
        'mode',
        choices=['train', 'api'],
        help='What to do: train (run training and testing) or api (start web service)'
    )
    
    # Add optional port argument for the API
    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='Port number for the web API (default: 5000)'
    )
    
    # Parse the command line arguments
    args = parser.parse_args()
    
    # Run the appropriate function based on the mode
    if args.mode == 'train':
        run_training()
    elif args.mode == 'api':
        run_api()

if __name__ == "__main__":
    main()
