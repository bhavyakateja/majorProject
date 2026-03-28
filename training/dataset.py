"""
Dataset class for Plant Disease Classification
Handles loading and preprocessing of plant disease images
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, Optional, List, Dict
import json


class PlantDiseaseDataset(Dataset):
    """
    Dataset class for plant disease images
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        transform: Optional[transforms.Compose] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        include_severity: bool = True
    ):
        """
        Initialize dataset
        
        Args:
            root_dir: Root directory containing class folders
            split: 'train', 'val', or 'test'
            transform: Image transformations
            class_to_idx: Mapping from class name to index
            include_severity: Whether to include severity labels
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.include_severity = include_severity
        
        # Get all image paths and labels
        self.samples = []
        self.class_to_idx = class_to_idx if class_to_idx else {}
        
        self._load_samples()
        
        # Create reverse mapping
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
    def _load_samples(self):
        """Load all image samples from directory structure"""
        if not os.path.exists(self.root_dir):
            raise ValueError(f"Root directory does not exist: {self.root_dir}")
        
        # Expected structure: root_dir/class_name/images
        class_dirs = sorted([d for d in os.listdir(self.root_dir) 
                            if os.path.isdir(os.path.join(self.root_dir, d))])
        
        if not self.class_to_idx:
            # Create class mapping
            self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_dirs)}
        
        # Load samples
        for class_name in class_dirs:
            if class_name not in self.class_to_idx:
                continue
                
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # Get all images in class directory
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    
                    # Default severity (can be loaded from metadata if available)
                    severity = self._extract_severity_from_filename(img_name)
                    
                    self.samples.append({
                        'path': img_path,
                        'label': class_idx,
                        'class_name': class_name,
                        'severity': severity
                    })
    
    def _extract_severity_from_filename(self, filename: str) -> float:
        """
        Extract severity from filename if encoded
        Format: imagename_severity_0.5.jpg
        Otherwise return random value for demonstration
        """
        try:
            if '_severity_' in filename.lower():
                parts = filename.lower().split('_severity_')
                severity_str = parts[1].split('.')[0]
                return float(severity_str)
        except:
            pass
        
        # Default: random severity for demonstration
        # In production, this should be loaded from annotations
        return np.random.uniform(0.0, 1.0)
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float]:
        """
        Get item by index
        
        Args:
            idx: Index
            
        Returns:
            Tuple of (image, label, severity)
        """
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['path']).convert('RGB')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        label = sample['label']
        severity = sample['severity']
        
        if self.include_severity:
            return image, label, severity
        else:
            return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for imbalanced datasets
        
        Returns:
            Class weights tensor
        """
        class_counts = {}
        for sample in self.samples:
            label = sample['label']
            class_counts[label] = class_counts.get(label, 0) + 1
        
        num_classes = len(self.class_to_idx)
        total_samples = len(self.samples)
        
        weights = []
        for i in range(num_classes):
            count = class_counts.get(i, 1)
            weight = total_samples / (num_classes * count)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float32)
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        class_distribution = {}
        severity_distribution = []
        
        for sample in self.samples:
            class_name = sample['class_name']
            class_distribution[class_name] = class_distribution.get(class_name, 0) + 1
            severity_distribution.append(sample['severity'])
        
        return {
            'total_samples': len(self.samples),
            'num_classes': len(self.class_to_idx),
            'class_distribution': class_distribution,
            'severity_mean': np.mean(severity_distribution),
            'severity_std': np.std(severity_distribution)
        }


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    augment_train: bool = True
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], Dict]:
    """
    Create dataloaders for training, validation, and testing
    
    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        test_dir: Test data directory (optional)
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Image size
        augment_train: Whether to apply augmentation to training data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, metadata)
    """
    from .augmentations import get_train_transforms, get_val_transforms
    
    # Get transforms
    train_transform = get_train_transforms(image_size) if augment_train else get_val_transforms(image_size)
    val_transform = get_val_transforms(image_size)
    
    # Create datasets
    train_dataset = PlantDiseaseDataset(train_dir, split='train', transform=train_transform)
    val_dataset = PlantDiseaseDataset(
        val_dir, 
        split='val', 
        transform=val_transform,
        class_to_idx=train_dataset.class_to_idx
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = None
    if test_dir and os.path.exists(test_dir):
        test_dataset = PlantDiseaseDataset(
            test_dir, 
            split='test', 
            transform=val_transform,
            class_to_idx=train_dataset.class_to_idx
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    # Metadata
    metadata = {
        'class_to_idx': train_dataset.class_to_idx,
        'idx_to_class': train_dataset.idx_to_class,
        'num_classes': len(train_dataset.class_to_idx),
        'train_stats': train_dataset.get_statistics(),
        'val_stats': val_dataset.get_statistics()
    }
    
    return train_loader, val_loader, test_loader, metadata


class CustomCollate:
    """Custom collate function for DataLoader"""
    
    def __init__(self, mixup_alpha: float = 0.0, cutmix_alpha: float = 0.0):
        """
        Initialize custom collate
        
        Args:
            mixup_alpha: Alpha parameter for MixUp
            cutmix_alpha: Alpha parameter for CutMix
        """
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
    
    def __call__(self, batch: List) -> Tuple:
        """Apply mixup or cutmix if enabled"""
        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        severities = torch.tensor([item[2] for item in batch])
        
        # Apply MixUp or CutMix
        if self.mixup_alpha > 0 and np.random.rand() < 0.5:
            images, labels_a, labels_b, lam = self._mixup(images, labels)
            return images, (labels_a, labels_b, lam), severities
        elif self.cutmix_alpha > 0 and np.random.rand() < 0.5:
            images, labels_a, labels_b, lam = self._cutmix(images, labels)
            return images, (labels_a, labels_b, lam), severities
        else:
            return images, labels, severities
    
    def _mixup(self, images, labels):
        """Apply MixUp augmentation"""
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam
    
    def _cutmix(self, images, labels):
        """Apply CutMix augmentation"""
        lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)
        images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda to match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size()[-1] * images.size()[-2]))
        
        labels_a, labels_b = labels, labels[index]
        
        return images, labels_a, labels_b, lam
    
    def _rand_bbox(self, size, lam):
        """Generate random bounding box for CutMix"""
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2


if __name__ == "__main__":
    print("Dataset module loaded successfully")
    print("Use PlantDiseaseDataset for loading data")
    print("Use create_dataloaders for creating train/val/test loaders")
