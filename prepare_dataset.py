"""
Dataset Preparation Script for KrishiDrishti AI
Creates directory structure and provides options to download/prepare sample data
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import shutil
import urllib.request
import urllib.error
import random
from tqdm import tqdm


# Define disease classes supported by the model
DISEASE_CLASSES = [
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
]


class DatasetPreparator:
    """Handle dataset preparation and organization"""
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
    
    def __init__(self, base_dir: str = "data"):
        """
        Initialize dataset preparator
        
        Args:
            base_dir: Base directory for datasets
        """
        self.base_dir = Path(base_dir)
        self.train_dir = self.base_dir / "train"
        self.val_dir = self.base_dir / "val"
        self.test_dir = self.base_dir / "test"

    def discover_classes(self, source_dir: str) -> List[str]:
        """Discover class folders that contain supported images."""
        source_path = Path(source_dir)
        discovered_classes = []

        if not source_path.exists():
            return discovered_classes

        for class_dir in sorted([path for path in source_path.iterdir() if path.is_dir()]):
            has_images = any(
                path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
                for path in class_dir.iterdir()
            )
            if has_images:
                discovered_classes.append(class_dir.name)

        return discovered_classes

    def create_directory_structure(self, disease_classes: List[str] = None) -> bool:
        """
        Create necessary directory structure for datasets
        
        Returns:
            True if successful, False otherwise
        """
        try:
            print("[1/3] Creating directory structure...")
            disease_classes = disease_classes or DISEASE_CLASSES
            
            for disease in disease_classes:
                # Create class directories for train, val, test
                self.train_dir.joinpath(disease).mkdir(parents=True, exist_ok=True)
                self.val_dir.joinpath(disease).mkdir(parents=True, exist_ok=True)
                self.test_dir.joinpath(disease).mkdir(parents=True, exist_ok=True)
            
            print(f"[OK] Created {len(disease_classes) * 3} class directories")
            print(f"  - Train: {self.train_dir}")
            print(f"  - Val:   {self.val_dir}")
            print(f"  - Test:  {self.test_dir}")
            
            return True
        except Exception as e:
            print(f"[ERROR] Error creating directories: {e}")
            return False
    
    def create_metadata_file(self, disease_classes: List[str] = None) -> bool:
        """
        Create metadata file with disease classes
        
        Returns:
            True if successful, False otherwise
        """
        try:
            print("\n[2/3] Creating metadata file...")
            disease_classes = disease_classes or DISEASE_CLASSES
            self.base_dir.mkdir(parents=True, exist_ok=True)
            
            metadata = {
                "dataset_name": "KrishiDrishti Plant Disease Dataset",
                "version": "1.0.0",
                "disease_classes": disease_classes,
                "num_classes": len(disease_classes),
                "splits": ["train", "val", "test"],
                "class_counts": {disease: 0 for disease in disease_classes},
                "total_images": 0,
                "description": "Plant disease classification dataset organized by disease type"
            }
            
            metadata_path = self.base_dir / "dataset_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"[OK] Created metadata file: {metadata_path}")
            print(f"  - Classes: {len(disease_classes)}")
            
            return True
        except Exception as e:
            print(f"[ERROR] Error creating metadata: {e}")
            return False
    
    def create_readme(self, disease_classes: List[str] = None) -> bool:
        """
        Create README with dataset structure information
        
        Returns:
            True if successful, False otherwise
        """
        try:
            print("\n[3/3] Creating dataset README...")
            disease_classes = disease_classes or DISEASE_CLASSES
            self.base_dir.mkdir(parents=True, exist_ok=True)
            
            readme_content = f"""# KrishiDrishti AI - Dataset Structure

## Overview
This directory contains plant disease images organized by disease type for training the Vision Transformer (ViT) model.

## Directory Structure
```
data/
├── train/          # Training set (70% of data)
│   ├── Tomato___Early_blight/
│   ├── Tomato___Late_blight/
│   ├── ... (other disease classes)
│   └── Tomato___healthy/
├── val/            # Validation set (15% of data)
│   └── (same structure as train/)
├── test/           # Test set (15% of data)
│   └── (same structure as train/)
└── dataset_metadata.json
```

## Supported Disease Classes ({len(disease_classes)})
{chr(10).join(f"- {disease}" for disease in disease_classes)}

## Data Format
- **File Format**: JPEG (.jpg) or PNG (.png)
- **Image Size**: No strict size (automatically resized to 224x224)
- **File Naming**: Any naming convention is acceptable
- **Severity Encoding** (Optional): Use format `image_severity_0.5.jpg` for severity labeling

## How to Add Images

### Option 1: Manual Organization
1. Place your crop disease images in the corresponding class folder
2. Organize into train/val/test splits (70/15/15 recommended)
3. Run `validate_dataset.py` to check your data organization

Example:
```
data/train/Tomato___Early_blight/image1.jpg
data/train/Tomato___Early_blight/image2.jpg
data/val/Tomato___Early_blight/image3.jpg
```

### Option 2: Using Sample Dataset
Download the PlantVillage dataset:
```bash
python prepare_dataset.py --download-samples
```

### Option 3: Data Splitting
If you have all images in one directory, use:
```bash
python prepare_dataset.py --split-data /path/to/source/data --ratio 0.7 0.15 0.15
```

## Dataset Statistics

Run this to get dataset statistics:
```python
from pathlib import Path
import json

data_dir = Path('data')
for split in ['train', 'val', 'test']:
    images = list((data_dir / split).rglob('*.jpg')) + list((data_dir / split).rglob('*.png'))
    print(f"{{split}}: {{len(images)}} images")
```

## Recommended Dataset Size
- **Minimum**: 10-20 images per class per split
- **Optimal**: 100-200 images per class per split
- **Best**: 500+ images per class per split

## Image Requirements
- **Image Quality**: High quality, well-lit images
- **Resolution**: Minimum 224x224 pixels recommended
- **Contrast**: Clear visibility of disease symptoms
- **Background**: Natural or plain background
- **Format**: JPEG, PNG supported

## Data Augmentation
The training pipeline includes automatic augmentation:
- Random crops
- Horizontal/Vertical flips
- Color jittering
- Rotation
- MixUp and CutMix

No need for extensive manual augmentation!

## Next Steps
1. **Populate the dataset** with your plant disease images
2. **Validate the dataset** python training/dataset.py --validate
3. **Start training** python training/train.py

## References
- PlantVillage Dataset: https://github.com/spMohanty/PlantVillage-Dataset
- Original Dataset Paper: https://arxiv.org/abs/1604.04004

## Notes
- Empty class directories will be skipped during training
- Images in subdirectories within class folders are not detected
- Keep class folder names exactly as defined in dataset_metadata.json
"""
            
            readme_path = self.base_dir / "README.md"
            with open(readme_path, 'w', encoding='utf-8') as f:
                f.write(readme_content)
            
            print(f"[OK] Created dataset README: {readme_path}")
            
            return True
        except Exception as e:
            print(f"[ERROR] Error creating README: {e}")
            return False
    
    def print_summary(self, disease_classes: List[str] = None) -> None:
        """Print summary of dataset structure"""
        disease_classes = disease_classes or DISEASE_CLASSES
        print("\n" + "="*60)
        print("DATASET PREPARATION COMPLETE")
        print("="*60)
        print(f"\nDataset Directory: {self.base_dir.absolute()}")
        print(f"\nDirectory Structure Created:")
        print(f"  Training:   {self.train_dir}")
        print(f"  Validation: {self.val_dir}")
        print(f"  Testing:    {self.test_dir}")
        print(f"\nDisease Classes ({len(disease_classes)}):")
        for i, disease in enumerate(disease_classes, 1):
            print(f"  {i:2d}. {disease}")
        print("\n" + "="*60)
        print("NEXT STEPS:")
        print("="*60)
        print("1. Add your plant disease images to the dataset directories")
        print("   - Place images in: data/train/ClassName/")
        print("   - Organize into val/test splits (70/15/15 recommended)")
        print("\n2. Validate your dataset:")
        print("   python validate_dataset.py")
        print("\n3. Start training:")
        print("   python training/train.py")
        print("\n4. For more info, see: data/README.md")
        print("="*60)

    def split_dataset(
        self,
        source_dir: str,
        ratios: Tuple[float, float, float],
        seed: int = 42,
        move_files: bool = False,
    ) -> bool:
        """
        Split a class-organized dataset into train/val/test folders.

        Expected source structure:
            source_dir/ClassName/image.jpg
        """
        source_path = Path(source_dir).resolve()
        destination_path = self.base_dir.resolve()

        if not source_path.exists():
            print(f"[ERROR] Source directory not found: {source_path}")
            return False

        if source_path == destination_path:
            print("[ERROR] Source directory cannot be the same as the destination data directory")
            return False

        train_ratio, val_ratio, test_ratio = ratios
        ratio_sum = train_ratio + val_ratio + test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            print(f"[ERROR] Split ratios must sum to 1.0, got {ratio_sum:.4f}")
            return False

        class_dirs = sorted([
            path for path in source_path.iterdir()
            if path.is_dir()
        ])

        if not class_dirs:
            print(f"[ERROR] No class directories found in {source_path}")
            return False

        print("\n[4/4] Splitting dataset into train/val/test...")
        print(f"  Source: {source_path}")
        print(f"  Ratios: train={train_ratio:.0%}, val={val_ratio:.0%}, test={test_ratio:.0%}")
        print(f"  Mode:   {'move' if move_files else 'copy'}")
        print(f"  Seed:   {seed}")

        rng = random.Random(seed)
        total_copied = 0
        split_totals = {"train": 0, "val": 0, "test": 0}

        for class_dir in class_dirs:
            class_name = class_dir.name
            image_files = sorted([
                path for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ])

            if not image_files:
                print(f"  - Skipping {class_name}: no supported images found")
                continue

            rng.shuffle(image_files)
            total_images = len(image_files)
            train_count = int(total_images * train_ratio)
            val_count = int(total_images * val_ratio)
            test_count = total_images - train_count - val_count

            split_map = {
                "train": image_files[:train_count],
                "val": image_files[train_count:train_count + val_count],
                "test": image_files[train_count + val_count:],
            }

            for split_name, files in split_map.items():
                target_dir = self.base_dir / split_name / class_name
                target_dir.mkdir(parents=True, exist_ok=True)

                for file_path in files:
                    destination = target_dir / file_path.name
                    if destination.exists():
                        destination = self._deduplicate_destination(target_dir, file_path.name)

                    if move_files:
                        shutil.move(str(file_path), str(destination))
                    else:
                        shutil.copy2(file_path, destination)

                split_totals[split_name] += len(files)

            total_copied += total_images
            print(
                f"  - {class_name}: total={total_images}, "
                f"train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}"
            )

        self._update_metadata_counts()

        print("\nSplit complete:")
        print(f"  Total images processed: {total_copied}")
        print(f"  Train images: {split_totals['train']}")
        print(f"  Val images:   {split_totals['val']}")
        print(f"  Test images:  {split_totals['test']}")
        return True

    def repartition_existing_splits(
        self,
        ratios: Tuple[float, float, float],
        seed: int = 42,
        source_split: str = "train",
    ) -> bool:
        """
        Rebuild train/val/test from one existing split when current splits are duplicated.
        """
        valid_splits = {"train", "val", "test"}
        if source_split not in valid_splits:
            print(f"[ERROR] source_split must be one of {sorted(valid_splits)}, got {source_split}")
            return False

        source_dir = self.base_dir / source_split
        if not source_dir.exists():
            print(f"[ERROR] Source split directory not found: {source_dir}")
            return False

        temp_source_dir = self.base_dir.parent / f"{self.base_dir.name}_split_source_tmp"
        if temp_source_dir.exists():
            shutil.rmtree(temp_source_dir)

        print("\nPreparing to repartition existing dataset splits...")
        print(f"  Using existing '{source_split}' as the unique source dataset")
        print(f"  Temporary source: {temp_source_dir}")

        shutil.move(str(source_dir), str(temp_source_dir))
        try:
            if self.base_dir.exists():
                shutil.rmtree(self.base_dir)

            self.base_dir.mkdir(parents=True, exist_ok=True)
            source_classes = self.discover_classes(str(temp_source_dir))
            if not self.create_metadata_file(source_classes):
                return False
            if not self.create_readme(source_classes):
                return False

            return self.split_dataset(
                source_dir=str(temp_source_dir),
                ratios=ratios,
                seed=seed,
                move_files=True,
            )
        finally:
            if temp_source_dir.exists():
                shutil.rmtree(temp_source_dir, ignore_errors=True)

    def _deduplicate_destination(self, target_dir: Path, filename: str) -> Path:
        """Create a non-conflicting destination filename when needed."""
        stem = Path(filename).stem
        suffix = Path(filename).suffix
        counter = 1

        while True:
            candidate = target_dir / f"{stem}_{counter}{suffix}"
            if not candidate.exists():
                return candidate
            counter += 1

    def _update_metadata_counts(self) -> None:
        """Refresh metadata counts after splitting."""
        metadata_path = self.base_dir / "dataset_metadata.json"
        if not metadata_path.exists():
            return

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        split_counts = {}
        total_images = 0
        class_counts = {}
        metadata_classes = metadata.get("disease_classes", DISEASE_CLASSES)

        for split_name in ["train", "val", "test"]:
            split_dir = self.base_dir / split_name
            split_total = 0

            for disease in metadata_classes:
                class_dir = split_dir / disease
                count = 0
                if class_dir.exists():
                    count = len([
                        path for path in class_dir.iterdir()
                        if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
                    ])
                class_counts[disease] = class_counts.get(disease, 0) + count
                split_total += count

            split_counts[split_name] = split_total
            total_images += split_total

        metadata["class_counts"] = class_counts
        metadata["split_counts"] = split_counts
        metadata["total_images"] = total_images

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Prepare dataset structure for KrishiDrishti AI"
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default="data",
        help="Base directory for datasets (default: data)"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing dataset directories before creating new ones"
    )
    parser.add_argument(
        "--split-data",
        type=str,
        default=None,
        help="Source directory with class folders to split into train/val/test"
    )
    parser.add_argument(
        "--ratio",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        default=(0.7, 0.15, 0.15),
        help="Split ratios for train/val/test (default: 0.7 0.15 0.15)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic splitting"
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files from the source directory instead of copying them"
    )
    parser.add_argument(
        "--repartition-existing",
        action="store_true",
        help="Rebuild train/val/test from one existing split when the current splits contain duplicates"
    )
    parser.add_argument(
        "--source-split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Existing split to treat as the unique source when using --repartition-existing"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("KrishiDrishti AI - Dataset Preparation")
    print("="*60)
    
    # Initialize preparator
    preparator = DatasetPreparator(args.base_dir)
    source_classes = None

    if args.split_data:
        source_classes = preparator.discover_classes(args.split_data)
        if not source_classes:
            print(f"\n[ERROR] No image-containing class folders found in: {args.split_data}")
            return 1

    if args.repartition_existing:
        success = preparator.repartition_existing_splits(
            ratios=tuple(args.ratio),
            seed=args.seed,
            source_split=args.source_split
        )
        if success:
            with open(preparator.base_dir / "dataset_metadata.json", "r", encoding="utf-8") as f:
                metadata = json.load(f)
            preparator.print_summary(metadata.get("disease_classes"))
            return 0
        print("\n[ERROR] Dataset repartition had errors")
        return 1
    
    # Clean if requested
    if args.clean and preparator.base_dir.exists():
        print(f"Removing existing dataset directory: {preparator.base_dir}")
        shutil.rmtree(preparator.base_dir)
    
    # Create structure
    success = True
    if args.split_data:
        success = preparator.create_metadata_file(source_classes) and success
        success = preparator.create_readme(source_classes) and success
    else:
        success = preparator.create_directory_structure() and success
        success = preparator.create_metadata_file() and success
        success = preparator.create_readme() and success
    if success and args.split_data:
        success = preparator.split_dataset(
            source_dir=args.split_data,
            ratios=tuple(args.ratio),
            seed=args.seed,
            move_files=args.move
        ) and success
    
    if success:
        preparator.print_summary(source_classes)
        return 0
    else:
        print("\n[ERROR] Dataset preparation had errors")
        return 1


if __name__ == "__main__":
    sys.exit(main())
