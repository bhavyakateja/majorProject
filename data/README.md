# KrishiDrishti AI - Dataset Structure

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

## Supported Disease Classes (15)
- Pepper__bell___Bacterial_spot
- Pepper__bell___healthy
- Potato___Early_blight
- Potato___healthy
- Potato___Late_blight
- Tomato__Target_Spot
- Tomato__Tomato_mosaic_virus
- Tomato__Tomato_YellowLeaf__Curl_Virus
- Tomato_Bacterial_spot
- Tomato_Early_blight
- Tomato_healthy
- Tomato_Late_blight
- Tomato_Leaf_Mold
- Tomato_Septoria_leaf_spot
- Tomato_Spider_mites_Two_spotted_spider_mite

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
    print(f"{split}: {len(images)} images")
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
