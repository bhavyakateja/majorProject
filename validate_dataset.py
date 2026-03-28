"""
Dataset Validation and Statistics Script
Validates dataset structure and provides useful statistics
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter


class DatasetValidator:
    """Validate and analyze dataset structure"""
    
    VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    
    def __init__(self, data_dir: str = "data"):
        """Initialize validator"""
        self.data_dir = Path(data_dir)
        self.stats = {
            'train': {},
            'val': {},
            'test': {},
            'total': 0,
            'errors': []
        }
    
    def validate(self) -> bool:
        """
        Validate dataset structure
        
        Returns:
            True if dataset is valid, False otherwise
        """
        print("="*70)
        print("DATASET VALIDATION")
        print("="*70)
        
        if not self.data_dir.exists():
            print(f"✗ Dataset directory not found: {self.data_dir}")
            return False
        
        print(f"\nDataset directory: {self.data_dir.absolute()}\n")
        
        # Check each split
        all_valid = True
        for split in ['train', 'val', 'test']:
            split_dir = self.data_dir / split
            if not split_dir.exists():
                self.stats['errors'].append(f"Missing {split} directory")
                all_valid = False
                continue
            
            print(f"Validating {split.upper()} split...")
            split_valid = self._validate_split(split_dir, split)
            all_valid = all_valid and split_valid
        
        # Print summary
        self._print_summary()
        
        return all_valid
    
    def _validate_split(self, split_dir: Path, split_name: str) -> bool:
        """
        Validate a single split
        
        Args:
            split_dir: Path to split directory
            split_name: Name of split (train/val/test)
            
        Returns:
            True if split is valid
        """
        valid = True
        class_counts = {}
        
        # Get all class directories
        class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        
        if not class_dirs:
            print(f"  ✗ No class directories found in {split_dir}")
            self.stats['errors'].append(f"No classes in {split_name}")
            return False
        
        # Validate each class
        for class_dir in class_dirs:
            # Get all images
            images = []
            for ext in self.VALID_EXTENSIONS:
                images.extend(class_dir.glob(f"*{ext}"))
            
            images = list(images)
            
            # Check if class has images
            if not images:
                status = "⚠"  # Warning but not critical
                valid_class = True
            else:
                status = "✓"
                valid_class = True
            
            class_counts[class_dir.name] = len(images)
            print(f"  {status} {class_dir.name}: {len(images)} images")
        
        self.stats[split_name] = class_counts
        total = sum(class_counts.values())
        self.stats['total'] += total
        print(f"  Total: {total} images in {split_name}\n")
        
        return valid
    
    def _print_summary(self) -> None:
        """Print validation summary"""
        print("="*70)
        print("DATASET STATISTICS")
        print("="*70)
        
        # Dataset split stats
        print("\nImages per split:")
        train_count = sum(self.stats['train'].values())
        val_count = sum(self.stats['val'].values())
        test_count = sum(self.stats['test'].values())
        total = train_count + val_count + test_count
        
        print(f"  Train: {train_count:,}")
        print(f"  Val:   {val_count:,}")
        print(f"  Test:  {test_count:,}")
        print(f"  Total: {total:,}")
        
        if total > 0:
            print(f"\nSplit percentages:")
            print(f"  Train: {train_count/total*100:6.2f}%")
            print(f"  Val:   {val_count/total*100:6.2f}%")
            print(f"  Test:  {test_count/total*100:6.2f}%")
        
        # Class distribution
        print("\nImages per class (Train):")
        if self.stats['train']:
            sorted_classes = sorted(self.stats['train'].items(), key=lambda x: x[1], reverse=True)
            for class_name, count in sorted_classes:
                bar = "█" * (count // max(1, max(v for _, v in sorted_classes)) * 40)
                print(f"  {class_name:40s} | {count:4d} {bar}")
        
        # Warnings and errors
        if self.stats['errors']:
            print("\nErrors/Warnings:")
            for error in self.stats['errors']:
                print(f"  ⚠ {error}")
        
        # Recommendations
        print("\nRecommendations:")
        if total == 0:
            print("  ⚠ No images found. Please add images to the dataset directories.")
        elif total < 100:
            print("  ⚠ Very small dataset. Consider adding more images for better model training.")
        elif total < 1000:
            print("  ⚠ Small dataset. More images will improve model accuracy.")
        else:
            print("  ✓ Dataset size is adequate for training.")
        
        if train_count > 0:
            min_class = min(self.stats['train'].values())
            if min_class == 0:
                print("  ⚠ Some classes have no training images. Add images to all classes.")
            elif min_class < 20:
                print("  ⚠ Some classes have very few images. Try to balance class distribution.")
        
        print("\n" + "="*70)
    
    def generate_config(self, output_file: str = "data/dataset_config.json") -> None:
        """
        Generate configuration file for training
        
        Args:
            output_file: Output config file path
        """
        config = {
            "num_classes": len(self.stats['train']),
            "class_names": list(self.stats['train'].keys()),
            "num_train": sum(self.stats['train'].values()),
            "num_val": sum(self.stats['val'].values()),
            "num_test": sum(self.stats['test'].values()),
            "class_distribution": {
                "train": self.stats['train'],
                "val": self.stats['val'],
                "test": self.stats['test']
            }
        }
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"\n✓ Configuration file created: {output_file}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Validate KrishiDrishti AI dataset structure"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Dataset directory (default: data)"
    )
    parser.add_argument(
        "--generate-config",
        action="store_true",
        help="Generate training config from dataset statistics"
    )
    
    args = parser.parse_args()
    
    validator = DatasetValidator(args.data_dir)
    valid = validator.validate()
    
    if args.generate_config:
        validator.generate_config()
    
    return 0 if valid else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
