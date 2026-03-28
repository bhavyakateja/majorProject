"""
Image Validator for Plant Disease Detection
Validates image quality before processing
"""

import cv2
import numpy as np
from PIL import Image
import os
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of image validation"""
    is_valid: bool
    error_message: Optional[str] = None
    warnings: list = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class ImageValidator:
    """
    Validates images for quality and format
    """
    
    def __init__(
        self,
        min_width: int = 224,
        min_height: int = 224,
        max_file_size_mb: float = 10.0,
        blur_threshold: float = 100.0,
        allowed_formats: tuple = ('.jpg', '.jpeg', '.png')
    ):
        """
        Initialize image validator
        
        Args:
            min_width: Minimum image width
            min_height: Minimum image height
            max_file_size_mb: Maximum file size in MB
            blur_threshold: Threshold for blur detection (Laplacian variance)
            allowed_formats: Allowed image formats
        """
        self.min_width = min_width
        self.min_height = min_height
        self.max_file_size_mb = max_file_size_mb
        self.blur_threshold = blur_threshold
        self.allowed_formats = allowed_formats
    
    def validate(self, image_path: str) -> ValidationResult:
        """
        Validate an image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            ValidationResult object
        """
        warnings = []
        
        # Check if file exists
        if not os.path.exists(image_path):
            return ValidationResult(False, f"File not found: {image_path}")
        
        # Check file format
        if not self._check_format(image_path):
            return ValidationResult(
                False,
                f"Invalid format. Allowed: {self.allowed_formats}"
            )
        
        # Check file size
        file_size_mb = os.path.getsize(image_path) / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            return ValidationResult(
                False,
                f"File too large: {file_size_mb:.2f}MB (max: {self.max_file_size_mb}MB)"
            )
        
        # Load image
        try:
            image = Image.open(image_path)
            image_np = np.array(image)
        except Exception as e:
            return ValidationResult(False, f"Failed to load image: {str(e)}")
        
        # Check if image can be converted to RGB
        try:
            if image.mode != 'RGB':
                image = image.convert('RGB')
                warnings.append(f"Image converted from {image.mode} to RGB")
        except Exception as e:
            return ValidationResult(False, f"Failed to convert to RGB: {str(e)}")
        
        # Check dimensions
        width, height = image.size
        if width < self.min_width or height < self.min_height:
            return ValidationResult(
                False,
                f"Image too small: {width}x{height} (min: {self.min_width}x{self.min_height})"
            )
        
        # Check for blur
        blur_score = self._detect_blur(image_np)
        if blur_score < self.blur_threshold:
            warnings.append(
                f"Image may be blurry (score: {blur_score:.2f}, threshold: {self.blur_threshold})"
            )
        
        # Check brightness
        brightness = self._check_brightness(image_np)
        if brightness < 40:
            warnings.append(f"Image is too dark (brightness: {brightness:.2f})")
        elif brightness > 215:
            warnings.append(f"Image is too bright (brightness: {brightness:.2f})")
        
        # Check if image is mostly uniform (likely not a plant image)
        if self._is_uniform(image_np):
            warnings.append("Image appears to be mostly uniform - may not be a plant image")
        
        return ValidationResult(True, None, warnings)
    
    def _check_format(self, image_path: str) -> bool:
        """Check if image format is allowed"""
        ext = os.path.splitext(image_path.lower())[1]
        return ext in self.allowed_formats
    
    def _detect_blur(self, image: np.ndarray) -> float:
        """
        Detect blur using Laplacian variance
        
        Args:
            image: Image as numpy array
            
        Returns:
            Blur score (higher = sharper)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        
        return float(variance)
    
    def _check_brightness(self, image: np.ndarray) -> float:
        """
        Check image brightness
        
        Args:
            image: Image as numpy array
            
        Returns:
            Average brightness (0-255)
        """
        if len(image.shape) == 3:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        return float(np.mean(gray))
    
    def _is_uniform(self, image: np.ndarray, threshold: float = 20.0) -> bool:
        """
        Check if image is mostly uniform
        
        Args:
            image: Image as numpy array
            threshold: Standard deviation threshold
            
        Returns:
            True if image is mostly uniform
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        std = np.std(gray)
        return std < threshold
    
    def validate_batch(self, image_paths: list) -> dict:
        """
        Validate multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'valid': [],
            'invalid': [],
            'warnings': []
        }
        
        for path in image_paths:
            result = self.validate(path)
            
            if result.is_valid:
                results['valid'].append(path)
                if result.warnings:
                    results['warnings'].append({
                        'path': path,
                        'warnings': result.warnings
                    })
            else:
                results['invalid'].append({
                    'path': path,
                    'error': result.error_message
                })
        
        return results


def validate_image(
    image_path: str,
    min_resolution: int = 224,
    blur_threshold: float = 100.0
) -> ValidationResult:
    """
    Quick validation function
    
    Args:
        image_path: Path to image
        min_resolution: Minimum resolution
        blur_threshold: Blur detection threshold
        
    Returns:
        ValidationResult
    """
    validator = ImageValidator(
        min_width=min_resolution,
        min_height=min_resolution,
        blur_threshold=blur_threshold
    )
    
    return validator.validate(image_path)


def check_image_quality(image: np.ndarray) -> dict:
    """
    Check image quality metrics
    
    Args:
        image: Image as numpy array
        
    Returns:
        Dictionary of quality metrics
    """
    validator = ImageValidator()
    
    metrics = {
        'blur_score': validator._detect_blur(image),
        'brightness': validator._check_brightness(image),
        'is_uniform': validator._is_uniform(image),
        'shape': image.shape
    }
    
    return metrics


if __name__ == "__main__":
    # Test the validator
    print("Image Validator Module")
    print("="*50)
    
    validator = ImageValidator()
    
    # Example usage
    print("\nValidator Configuration:")
    print(f"Min dimensions: {validator.min_width}x{validator.min_height}")
    print(f"Max file size: {validator.max_file_size_mb}MB")
    print(f"Blur threshold: {validator.blur_threshold}")
    print(f"Allowed formats: {validator.allowed_formats}")
    
    print("\nUse validate() method to validate images")
    print("Use validate_batch() to validate multiple images")
