"""
Data Augmentation Pipeline for Plant Disease Classification
Includes various augmentations to improve model generalization
"""

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image, ImageFilter
import random
from typing import Tuple


class GaussianNoise:
    """Add Gaussian noise to image"""
    
    def __init__(self, mean: float = 0.0, std: float = 0.05):
        """
        Initialize Gaussian noise transform
        
        Args:
            mean: Mean of Gaussian noise
            std: Standard deviation of Gaussian noise
        """
        self.mean = mean
        self.std = std
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian noise"""
        if isinstance(img, Image.Image):
            img = F.to_tensor(img)
        
        noise = torch.randn_like(img) * self.std + self.mean
        noisy_img = img + noise
        noisy_img = torch.clamp(noisy_img, 0, 1)
        
        return noisy_img


class RandomGaussianBlur:
    """Randomly apply Gaussian blur"""
    
    def __init__(self, kernel_size: int = 5, p: float = 0.5):
        """
        Initialize random Gaussian blur
        
        Args:
            kernel_size: Size of Gaussian kernel
            p: Probability of applying blur
        """
        self.kernel_size = kernel_size
        self.p = p
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply blur with probability p"""
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(radius=self.kernel_size))
        return img


class RandomColorJitter:
    """Enhanced color jitter for plant images"""
    
    def __init__(
        self, 
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        hue: float = 0.1,
        p: float = 0.8
    ):
        """
        Initialize color jitter
        
        Args:
            brightness: Brightness jitter factor
            contrast: Contrast jitter factor
            saturation: Saturation jitter factor
            hue: Hue jitter factor
            p: Probability of applying jitter
        """
        self.color_jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
        self.p = p
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply color jitter"""
        if random.random() < self.p:
            return self.color_jitter(img)
        return img


class RandomErasing:
    """Random erasing augmentation"""
    
    def __init__(
        self,
        p: float = 0.5,
        scale: Tuple[float, float] = (0.02, 0.33),
        ratio: Tuple[float, float] = (0.3, 3.3),
        value: float = 0
    ):
        """
        Initialize random erasing
        
        Args:
            p: Probability of applying erasing
            scale: Range of proportion of erased area
            ratio: Range of aspect ratio of erased area
            value: Erasing value
        """
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply random erasing"""
        if random.random() > self.p:
            return img
        
        if isinstance(img, Image.Image):
            img = F.to_tensor(img)
        
        for attempt in range(100):
            area = img.size()[1] * img.size()[2]
            
            target_area = random.uniform(self.scale[0], self.scale[1]) * area
            aspect_ratio = random.uniform(self.ratio[0], self.ratio[1])
            
            h = int(round(np.sqrt(target_area * aspect_ratio)))
            w = int(round(np.sqrt(target_area / aspect_ratio)))
            
            if w < img.size()[2] and h < img.size()[1]:
                x1 = random.randint(0, img.size()[1] - h)
                y1 = random.randint(0, img.size()[2] - w)
                
                img[:, x1:x1+h, y1:y1+w] = self.value
                return img
        
        return img


class RandomRotation90:
    """Random rotation by multiples of 90 degrees"""
    
    def __init__(self, p: float = 0.5):
        """
        Initialize random 90-degree rotation
        
        Args:
            p: Probability of applying rotation
        """
        self.p = p
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """Apply random 90-degree rotation"""
        if random.random() < self.p:
            angle = random.choice([90, 180, 270])
            return img.rotate(angle)
        return img


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Get training data transformations
    
    Args:
        image_size: Target image size
        
    Returns:
        Composed transforms for training
    """
    return transforms.Compose([
        # Resize and crop
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        
        # Geometric transformations
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        RandomRotation90(p=0.3),
        
        # Color transformations
        RandomColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.1,
            p=0.8
        ),
        
        # Blur
        RandomGaussianBlur(kernel_size=5, p=0.3),
        
        # Convert to tensor
        transforms.ToTensor(),
        
        # Add noise
        GaussianNoise(mean=0.0, std=0.03),
        
        # Random erasing
        transforms.RandomErasing(
            p=0.3,
            scale=(0.02, 0.33),
            ratio=(0.3, 3.3),
            value=0
        ),
        
        # Normalization (ImageNet stats)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Get validation/test data transformations
    
    Args:
        image_size: Target image size
        
    Returns:
        Composed transforms for validation/testing
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Get inference transformations
    
    Args:
        image_size: Target image size
        
    Returns:
        Composed transforms for inference
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Denormalize tensor for visualization
    
    Args:
        tensor: Normalized tensor
        
    Returns:
        Denormalized tensor
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    return tensor * std + mean


class TestTimeAugmentation:
    """
    Test-time augmentation for improved inference
    """
    
    def __init__(self, base_transform: transforms.Compose):
        """
        Initialize TTA
        
        Args:
            base_transform: Base transformation
        """
        self.base_transform = base_transform
    
    def __call__(self, image: Image.Image) -> list:
        """
        Generate multiple augmented versions
        
        Args:
            image: Input image
            
        Returns:
            List of augmented tensors
        """
        augmented = []
        
        # Original
        augmented.append(self.base_transform(image))
        
        # Horizontal flip
        augmented.append(self.base_transform(image.transpose(Image.FLIP_LEFT_RIGHT)))
        
        # Vertical flip
        augmented.append(self.base_transform(image.transpose(Image.FLIP_TOP_BOTTOM)))
        
        # Rotation variants
        for angle in [90, 180, 270]:
            augmented.append(self.base_transform(image.rotate(angle)))
        
        return augmented
    
    def aggregate_predictions(
        self, 
        predictions: list, 
        method: str = 'mean'
    ) -> torch.Tensor:
        """
        Aggregate predictions from multiple augmentations
        
        Args:
            predictions: List of prediction tensors
            method: Aggregation method ('mean' or 'max')
            
        Returns:
            Aggregated predictions
        """
        predictions = torch.stack(predictions)
        
        if method == 'mean':
            return predictions.mean(dim=0)
        elif method == 'max':
            return predictions.max(dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation method: {method}")


if __name__ == "__main__":
    # Test transforms
    print("Testing transforms...")
    
    # Create dummy image
    dummy_image = Image.new('RGB', (256, 256), color='green')
    
    # Test train transforms
    train_transform = get_train_transforms(224)
    augmented = train_transform(dummy_image)
    print(f"Train transform output shape: {augmented.shape}")
    
    # Test val transforms
    val_transform = get_val_transforms(224)
    transformed = val_transform(dummy_image)
    print(f"Val transform output shape: {transformed.shape}")
    
    # Test TTA
    tta = TestTimeAugmentation(val_transform)
    tta_outputs = tta(dummy_image)
    print(f"TTA outputs: {len(tta_outputs)} augmentations")
    
    print("\nAll transforms working correctly!")
