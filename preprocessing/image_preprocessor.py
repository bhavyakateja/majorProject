"""
Image Preprocessor for Plant Disease Detection
Handles image preprocessing and transformation
"""

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from typing import Tuple, Optional, Union


class ImagePreprocessor:
    """
    Preprocesses images for model inference
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        """
        Initialize preprocessor
        
        Args:
            target_size: Target image size (height, width)
            normalize: Whether to normalize with ImageNet stats
            mean: Mean values for normalization
            std: Standard deviation values for normalization
        """
        self.target_size = target_size
        self.normalize = normalize
        self.mean = mean
        self.std = std
        
        # Build transform pipeline
        self.transform = self._build_transform()
    
    def _build_transform(self) -> transforms.Compose:
        """Build transformation pipeline"""
        transform_list = [
            transforms.Resize(self.target_size),
            transforms.ToTensor()
        ]
        
        if self.normalize:
            transform_list.append(
                transforms.Normalize(mean=self.mean, std=self.std)
            )
        
        return transforms.Compose(transform_list)
    
    def preprocess(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_original: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, np.ndarray]]:
        """
        Preprocess an image for model inference
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            return_original: Whether to return original image
            
        Returns:
            Preprocessed tensor or tuple of (tensor, original_image)
        """
        # Load image
        if isinstance(image, str):
            pil_image = Image.open(image).convert('RGB')
            original = np.array(pil_image)
        elif isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if image.shape[2] == 3 and self._is_bgr(image):
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image.astype(np.uint8))
            original = image
        elif isinstance(image, Image.Image):
            pil_image = image.convert('RGB')
            original = np.array(pil_image)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        # Apply transformations
        tensor = self.transform(pil_image)
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        if return_original:
            return tensor, original
        else:
            return tensor
    
    def _is_bgr(self, image: np.ndarray) -> bool:
        """
        Heuristic to check if image is in BGR format
        Assumes images loaded with OpenCV are BGR
        """
        # Simple heuristic: if mean of blue channel > red channel, likely BGR
        if len(image.shape) == 3 and image.shape[2] == 3:
            mean_blue = np.mean(image[:, :, 0])
            mean_red = np.mean(image[:, :, 2])
            return mean_blue > mean_red * 1.1
        return False
    
    def preprocess_batch(
        self,
        images: list,
        return_original: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, list]]:
        """
        Preprocess a batch of images
        
        Args:
            images: List of images
            return_original: Whether to return original images
            
        Returns:
            Batch tensor or tuple of (batch_tensor, original_images)
        """
        tensors = []
        originals = []
        
        for img in images:
            if return_original:
                tensor, original = self.preprocess(img, return_original=True)
                tensors.append(tensor)
                originals.append(original)
            else:
                tensor = self.preprocess(img, return_original=False)
                tensors.append(tensor)
        
        # Stack into batch
        batch_tensor = torch.cat(tensors, dim=0)
        
        if return_original:
            return batch_tensor, originals
        else:
            return batch_tensor
    
    def denormalize(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Denormalize tensor back to image
        
        Args:
            tensor: Normalized tensor (C, H, W) or (B, C, H, W)
            
        Returns:
            Denormalized image as numpy array
        """
        if len(tensor.shape) == 4:
            # Batch of images
            tensor = tensor[0]  # Take first image
        
        # Denormalize
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        
        denorm = tensor * std + mean
        denorm = torch.clamp(denorm, 0, 1)
        
        # Convert to numpy
        image = denorm.permute(1, 2, 0).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        
        return image
    
    def resize_with_aspect_ratio(
        self,
        image: np.ndarray,
        target_size: int = 224,
        pad_color: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio with padding
        
        Args:
            image: Input image
            target_size: Target size (square)
            pad_color: Padding color
            
        Returns:
            Resized and padded image
        """
        h, w = image.shape[:2]
        
        # Calculate scaling factor
        scale = target_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image
        padded = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
        
        # Calculate padding
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2
        
        # Place resized image in center
        padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return padded
    
    def apply_clahe(
        self,
        image: np.ndarray,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8)
    ) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input image
            clip_limit: Clipping limit
            tile_grid_size: Grid size for tiles
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    def remove_background(
        self,
        image: np.ndarray,
        method: str = 'grabcut'
    ) -> np.ndarray:
        """
        Remove background from plant image
        
        Args:
            image: Input image
            method: Background removal method ('grabcut' or 'threshold')
            
        Returns:
            Image with background removed
        """
        if method == 'grabcut':
            return self._remove_background_grabcut(image)
        elif method == 'threshold':
            return self._remove_background_threshold(image)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _remove_background_grabcut(self, image: np.ndarray) -> np.ndarray:
        """Remove background using GrabCut algorithm"""
        mask = np.zeros(image.shape[:2], np.uint8)
        
        # Initialize background and foreground models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Define rectangle containing foreground
        height, width = image.shape[:2]
        rect = (10, 10, width-10, height-10)
        
        # Apply GrabCut
        cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Create mask
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Apply mask
        result = image * mask2[:, :, np.newaxis]
        
        return result
    
    def _remove_background_threshold(self, image: np.ndarray) -> np.ndarray:
        """Remove background using simple thresholding"""
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Define range for green colors (plants)
        lower_green = np.array([25, 40, 40])
        upper_green = np.array([90, 255, 255])
        
        # Create mask
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Morphological operations to clean mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Apply mask
        result = cv2.bitwise_and(image, image, mask=mask)
        
        return result


def create_preprocessor(
    target_size: int = 224,
    normalize: bool = True
) -> ImagePreprocessor:
    """
    Factory function to create preprocessor
    
    Args:
        target_size: Target image size
        normalize: Whether to normalize
        
    Returns:
        ImagePreprocessor instance
    """
    return ImagePreprocessor(
        target_size=(target_size, target_size),
        normalize=normalize
    )


if __name__ == "__main__":
    # Test preprocessor
    print("Image Preprocessor Module")
    print("="*50)
    
    preprocessor = create_preprocessor(target_size=224)
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Preprocess
    tensor, original = preprocessor.preprocess(dummy_image, return_original=True)
    
    print(f"\nOriginal image shape: {original.shape}")
    print(f"Preprocessed tensor shape: {tensor.shape}")
    
    # Denormalize
    denorm = preprocessor.denormalize(tensor)
    print(f"Denormalized image shape: {denorm.shape}")
    
    print("\nPreprocessor working correctly!")
