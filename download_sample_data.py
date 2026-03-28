"""
Sample Data Downloader for KrishiDrishti AI
Downloads sample plant disease images for testing and training
"""

import os
import json
import argparse
from pathlib import Path
from typing import List
import urllib.request
import urllib.error
from tqdm import tqdm
import zipfile
import shutil


class SampleDataDownloader:
    """Handle downloading sample plant disease data"""
    
    # Public dataset sources
    DATASETS = {
        'plantvillage': {
            'name': 'PlantVillage Dataset',
            'url': 'https://github.com/spMohanty/PlantVillage-Dataset/archive/master.zip',
            'description': 'Comprehensive plant disease image dataset',
            'size': '~4GB'
        }
    }
    
    def __init__(self, data_dir: str = "data"):
        """Initialize downloader"""
        self.data_dir = Path(data_dir)
    
    def create_sample_structure(self) -> bool:
        """
        Create sample dataset with placeholder information
        
        Returns:
            True if successful
        """
        print("Creating sample dataset structure information...")
        
        sample_info = {
            "num_classes": 15,
            "classes": [
                "Tomato___Early_blight",
                "Tomato___Late_blight",
                "Tomato___Leaf_Mold",
                "Tomato___Bacterial_spot",
                "Tomato___Target_Spot",
                "Tomato___Mosaic_virus",
                "Tomato___YellowLeaf___Curl_Virus",
                "Tomato___healthy",
                "Potato___Early_blight",
                "Potato___Late_blight",
                "Potato___healthy",
                "Pepper___Bacterial_spot",
                "Pepper___healthy",
                "Corn___Common_Rust",
                "Corn___healthy",
            ],
            "instructions": {
                "option1": "Download PlantVillage dataset from: https://github.com/spMohanty/PlantVillage-Dataset",
                "option2": "Download from Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset",
                "option3": "Use custom crop disease images - organize by class name in train/val/test folders",
                "ratios": "Recommended split: 70% train, 15% validation, 15% test"
            },
            "image_requirements": {
                "format": ["JPEG (.jpg)", "PNG (.png)"],
                "min_resolution": "224x224 pixels",
                "quality": "High quality, well-lit images",
                "naming": "Any naming convention (images will be resized to 224x224 during preprocessing)"
            }
        }
        
        info_file = self.data_dir / "sample_data_info.json"
        with open(info_file, 'w') as f:
            json.dump(sample_info, f, indent=2)
        
        print(f"✓ Sample data information saved to {info_file}")
        return True
    
    def print_download_instructions(self) -> None:
        """Print instructions for obtaining sample data"""
        print("\n" + "="*70)
        print("HOW TO DOWNLOAD SAMPLE DATA")
        print("="*70)
        
        print("\n1. PLANTVILLAGE DATASET (Recommended)")
        print("-" * 70)
        print("   GitHub: https://github.com/spMohanty/PlantVillage-Dataset")
        print("   Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print("   ")
        print("   Steps:")
        print("   a) Download the dataset")
        print("   b) Extract to a temporary directory")
        print("   c) Copy images to data/train/, data/val/, data/test/ folders")
        print("      organized by disease class name")
        print("")
        
        print("2. CUSTOM DATASET")
        print("-" * 70)
        print("   Steps:")
        print("   a) Organize your images by disease class")
        print("   b) Place in corresponding folders:")
        print("      - data/train/Tomato___Early_blight/")
        print("      - data/val/Tomato___Early_blight/")
        print("      - data/test/Tomato___Early_blight/")
        print("   c) Run: python validate_dataset.py")
        print("")
        
        print("3. PUBLIC DATASETS")
        print("-" * 70)
        datasets = [
            ("PlantVillage", "https://github.com/spMohanty/PlantVillage-Dataset", "26,000+ images"),
            ("Kaggle Plant Diseases", "https://www.kaggle.com/", "Multiple datasets available"),
            ("Google Open Images", "https://storage.googleapis.com/openimages/web/", "Millions of images"),
        ]
        
        for name, url, info in datasets:
            print(f"   - {name}: {url}")
            print(f"     ({info})")
        
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        print("1. Download or prepare your dataset")
        print("2. Organize by disease class in train/val/test folders")
        print("3. Run: python validate_dataset.py")
        print("4. Run: python training/train.py")
        print("="*70 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Download or prepare sample data for KrishiDrishti AI"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Dataset directory (default: data)"
    )
    parser.add_argument(
        "--info-only",
        action="store_true",
        help="Only show download instructions without creating files"
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("KrishiDrishti AI - Sample Data Setup")
    print("="*70)
    
    downloader = SampleDataDownloader(args.data_dir)
    
    if not args.info_only:
        downloader.create_sample_structure()
    
    downloader.print_download_instructions()
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
