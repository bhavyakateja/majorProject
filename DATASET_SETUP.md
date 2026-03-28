# KrishiDrishti AI - Dataset Preparation Complete ✓

## Summary
The dataset directory structure has been successfully prepared for the KrishiDrishti AI project. The system is now ready to accept plant disease images for training.

## What Was Created

### Directory Structure
```
data/
├── train/              # Training images (70% recommended)
│   ├── Tomato___Early_blight/
│   ├── Tomato___Late_blight/
│   ├── Tomato___Leaf_Mold/
│   ├── Tomato___Bacterial_spot/
│   ├── Tomato___Target_Spot/
│   ├── Tomato___Mosaic_virus/
│   ├── Tomato___YellowLeaf___Curl_Virus/
│   ├── Tomato___healthy/
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   ├── Potato___healthy/
│   ├── Pepper___Bacterial_spot/
│   ├── Pepper___healthy/
│   ├── Corn___Common_Rust/
│   └── Corn___healthy/
├── val/                # Validation images (15% recommended)
│   └── (same structure as train/)
├── test/               # Test images (15% recommended)
│   └── (same structure as train/)
├── README.md           # Dataset documentation
├── dataset_metadata.json  # Class information
└── sample_data_info.json # Download instructions
```

### Supported Disease Classes (15 Total)
1. Tomato___Early_blight
2. Tomato___Late_blight
3. Tomato___Leaf_Mold
4. Tomato___Bacterial_spot
5. Tomato___Target_Spot
6. Tomato___Mosaic_virus
7. Tomato___YellowLeaf___Curl_Virus
8. Tomato___healthy
9. Potato___Early_blight
10. Potato___Late_blight
11. Potato___healthy
12. Pepper___Bacterial_spot
13. Pepper___healthy
14. Corn___Common_Rust
15. Corn___healthy

## How to Add Images

### Method 1: PlantVillage Dataset (Recommended)
1. Download from: https://github.com/spMohanty/PlantVillage-Dataset
2. Or from Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
3. Extract the dataset
4. Copy images to corresponding class folders in data/train/, data/val/, data/test/

### Method 2: Custom Images
1. Organize your crop disease images by disease class
2. Place them in the corresponding folders:
   ```
   data/train/Tomato___Early_blight/image1.jpg
   data/train/Tomato___Early_blight/image2.jpg
   data/val/Tomato___Early_blight/image3.jpg
   ```
3. Repeat for other classes and splits

### Method 3: From Existing Dataset
If you have all images in one folder:
```bash
# Copy images and organize them into train/val/test splits
# Example: 70/15/15 split
# You can create a Python script to automate this or organize manually
```

## Validation Commands

### Validate Dataset Structure
```bash
python validate_dataset.py
```
This will show:
- Number of images per split (train/val/test)
- Distribution across disease classes
- Warnings and recommendations
- Status of dataset readiness

### Check Dataset Statistics
```bash
python validate_dataset.py --generate-config
```
This creates a `dataset_config.json` file with class distribution stats.

## Dataset Requirements

### Image Format
- **Supported formats**: JPEG (.jpg), PNG (.png)
- **Size**: 224x224 pixels (minimum, will be resized automatically)
- **Quality**: High quality, well-lit images
- **Naming**: Any naming convention acceptable

### Recommended Dataset Size
| Size | Quality |
|------|---------|
| 10-20 images/class/split | Minimum for testing |
| 100-200 images/class/split | Good for training |
| 500+ images/class/split | Optimal for production |

### File Organization
```
data/
└── train/
    ├── Tomato___Early_blight/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── image3.jpg
    ├── Tomato___Late_blight/
    │   ├── image4.jpg
    │   └── image5.jpg
    └── ... (other classes)
```

## Next Steps

### 1. Obtain Images
- Download PlantVillage dataset, or
- Use your own crop disease images, or
- Find images on Kaggle or Google Open Images

### 2. Organize Images
```bash
# Place images in: data/train/ClassName/
# Optional: Organize into val/test splits (70/15/15 recommended)
```

### 3. Validate Dataset
```bash
python validate_dataset.py
```

### 4. Start Training
```bash
# Once validation passes
python training/train.py
```

### 5. Monitor Training
```bash
# In another terminal, start TensorBoard
tensorboard --logdir logs
```

## Training Configuration

The project uses a two-stage training approach:

### Stage 1: Linear Probing (Freeze Backbone)
- Epochs: 10
- Learning rate: 0.0003
- Freezes the ViT backbone, trains only the head
- Good for quick initial training

### Stage 2: Fine-tuning (Unfreeze Backbone)
- Epochs: 20
- Learning rate: 0.00001 (backbone), 0.0001 (head)
- Unfreezes all parameters for fine-tuning
- Better accuracy at cost of longer training time

## Useful Scripts

### prepare_dataset.py
Creates dataset directory structure
```bash
python prepare_dataset.py --base-dir data
```

### validate_dataset.py
Validates and shows dataset statistics
```bash
python validate_dataset.py --generate-config
```

### download_sample_data.py
Shows download instructions for sample data
```bash
python download_sample_data.py
```

## Training Pipeline

Once data is ready:
```bash
# Run full training (both stages)
python training/train.py

# Or run only stage 1
python training/train.py --stage 1

# Or run only stage 2
python training/train.py --stage 2

# Evaluate trained model
python training/evaluate.py --checkpoint weights/best_model.pth

# Start inference API
uvicorn backend.main:app --reload

# Start Streamlit UI
streamlit run frontend/app.py
```

## Important Notes

1. **Empty classes**: Classes with no images will be skipped during training
2. **Class naming**: Must use exact class names as defined in dataset_metadata.json
3. **Image validation**: The system performs automatic blur detection and quality checks
4. **Preprocessing**: Automatic CLAHE enhancement, background removal, and normalization
5. **Augmentation**: Automatic data augmentation (crops, flips, color jitter, rotation, MixUp, CutMix)

## Directory Verification

Run this to check your dataset:
```bash
# Show train split statistics
ls -R data/train | grep -c "\.jpg\|\.png"

# Show all images across splits
find data -name "*.jpg" -o -name "*.png" | wc -l
```

## References

- **PlantVillage Dataset**: https://github.com/spMohanty/PlantVillage-Dataset
- **Kaggle Plant Disease Datasets**: https://www.kaggle.com/search?q=plant+disease
- **Original PlantVillage Paper**: https://arxiv.org/abs/1604.04004
- **Vision Transformer (ViT)**: https://arxiv.org/abs/2010.11929

## Troubleshooting

### Issue: No images detected in validation
- **Solution**: Ensure images are directly in class folders (not in subfolders)
- Check file extensions are .jpg or .png
- Verify folder names match exactly

### Issue: Class folder empty warnings
- **Solution**: Either add images to the class or remove the empty folder
- Training will skip empty classes automatically

### Issue: Imbalanced dataset
- **Solution**: Add more images to underrepresented classes
- Use data augmentation (already enabled)
- Consider class weights during training

## Summary
Your KrishiDrishti AI dataset is now ready. Follow the steps above to populate it with plant disease images and start training!
