"""
Severity Head and Severity Estimation Logic
Estimates disease severity based on multiple factors
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict


class SeverityEstimator:
    """
    Estimates disease severity using attention density and image features
    """
    
    def __init__(self):
        """Initialize severity estimator with thresholds"""
        self.severity_thresholds = {
            'mild': (0.0, 0.33),
            'moderate': (0.33, 0.66),
            'severe': (0.66, 1.0)
        }
    
    def estimate_severity(
        self, 
        attention_map: np.ndarray,
        image: np.ndarray = None,
        model_score: float = None
    ) -> Tuple[str, float]:
        """
        Estimate severity based on attention map and optional image features
        
        Args:
            attention_map: Attention heatmap (H, W)
            image: Original image (H, W, C) - optional
            model_score: Model's severity prediction (0-1) - optional
            
        Returns:
            Tuple of (severity_level, severity_score)
        """
        factors = []
        
        # Factor 1: Model's direct severity prediction (if available)
        if model_score is not None:
            factors.append(model_score)
        
        # Factor 2: Attention density spread
        attention_density = self._calculate_attention_density(attention_map)
        factors.append(attention_density)
        
        # Factor 3: Percentage of activated pixels
        activation_percentage = self._calculate_activation_percentage(attention_map)
        factors.append(activation_percentage)
        
        # Factor 4: Lesion intensity (if image provided)
        if image is not None:
            lesion_intensity = self._calculate_lesion_intensity(attention_map, image)
            factors.append(lesion_intensity)
        
        # Factor 5: Texture gradient variance (if image provided)
        if image is not None:
            texture_variance = self._calculate_texture_variance(attention_map, image)
            factors.append(texture_variance)
        
        # Combine factors with weights
        weights = [0.35, 0.25, 0.20, 0.10, 0.10] if image is not None else [0.40, 0.35, 0.25]
        weights = weights[:len(factors)]
        weights = np.array(weights) / sum(weights)  # Normalize
        
        severity_score = float(np.dot(factors, weights))
        severity_score = np.clip(severity_score, 0.0, 1.0)
        
        # Map to severity level
        severity_level = self._score_to_level(severity_score)
        
        return severity_level, severity_score
    
    def _calculate_attention_density(self, attention_map: np.ndarray) -> float:
        """
        Calculate attention density spread
        Higher spread indicates more severe infection
        """
        # Normalize attention map
        attention_normalized = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        # Calculate entropy as measure of spread
        hist, _ = np.histogram(attention_normalized.flatten(), bins=50, range=(0, 1))
        hist = hist / (hist.sum() + 1e-8)
        entropy = -np.sum(hist * np.log(hist + 1e-8))
        
        # Normalize entropy to 0-1
        max_entropy = np.log(50)
        normalized_entropy = entropy / max_entropy
        
        return float(normalized_entropy)
    
    def _calculate_activation_percentage(self, attention_map: np.ndarray, threshold: float = 0.5) -> float:
        """
        Calculate percentage of highly activated pixels
        """
        # Normalize attention map
        attention_normalized = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        # Calculate percentage above threshold
        activated = (attention_normalized > threshold).astype(float)
        percentage = activated.mean()
        
        return float(percentage)
    
    def _calculate_lesion_intensity(self, attention_map: np.ndarray, image: np.ndarray) -> float:
        """
        Calculate lesion intensity in attended regions
        """
        # Normalize attention map
        attention_normalized = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        # Resize attention map to match image size if needed
        if attention_map.shape != image.shape[:2]:
            import cv2
            attention_normalized = cv2.resize(attention_normalized, (image.shape[1], image.shape[0]))
        
        # Convert image to grayscale if needed
        if len(image.shape) == 3:
            gray_image = np.mean(image, axis=2)
        else:
            gray_image = image
        
        # Mask with attention map (focus on attended regions)
        attended_regions = gray_image * (attention_normalized > 0.5)
        
        # Calculate intensity variance in attended regions
        if attended_regions.sum() > 0:
            intensity_std = np.std(attended_regions[attention_normalized > 0.5])
            # Normalize to 0-1 (assuming 8-bit images)
            intensity_score = np.clip(intensity_std / 128.0, 0, 1)
        else:
            intensity_score = 0.0
        
        return float(intensity_score)
    
    def _calculate_texture_variance(self, attention_map: np.ndarray, image: np.ndarray) -> float:
        """
        Calculate texture gradient variance in attended regions
        """
        import cv2
        
        # Normalize attention map
        attention_normalized = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
        
        # Resize attention map to match image size if needed
        if attention_map.shape != image.shape[:2]:
            attention_normalized = cv2.resize(attention_normalized, (image.shape[1], image.shape[0]))
        
        # Convert image to grayscale if needed
        if len(image.shape) == 3:
            gray_image = np.mean(image, axis=2).astype(np.uint8)
        else:
            gray_image = image.astype(np.uint8)
        
        # Calculate gradients
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Calculate variance in attended regions
        if (attention_normalized > 0.5).sum() > 0:
            texture_var = np.var(gradient_magnitude[attention_normalized > 0.5])
            # Normalize
            texture_score = np.clip(texture_var / 10000.0, 0, 1)
        else:
            texture_score = 0.0
        
        return float(texture_score)
    
    def _score_to_level(self, score: float) -> str:
        """
        Convert severity score to level category
        
        Args:
            score: Severity score between 0 and 1
            
        Returns:
            Severity level: 'Mild', 'Moderate', or 'Severe'
        """
        if score < self.severity_thresholds['mild'][1]:
            return "Mild"
        elif score < self.severity_thresholds['moderate'][1]:
            return "Moderate"
        else:
            return "Severe"
    
    def get_severity_description(self, severity_level: str) -> str:
        """Get human-readable description of severity level"""
        descriptions = {
            'Mild': 'Early stage infection with limited spread. Treatable with basic interventions.',
            'Moderate': 'Infection has spread noticeably. Requires prompt treatment.',
            'Severe': 'Advanced infection with significant damage. Requires immediate aggressive treatment.'
        }
        return descriptions.get(severity_level, 'Unknown severity level')


class SeverityHead(nn.Module):
    """
    Neural network head for severity prediction
    Separate from the main model for modularity
    """
    
    def __init__(self, input_dim: int = 768, hidden_dim: int = 256):
        """
        Initialize severity head
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
        """
        super(SeverityHead, self).__init__()
        
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input features (batch_size, input_dim)
            
        Returns:
            Severity scores (batch_size, 1)
        """
        return self.network(x)


if __name__ == "__main__":
    # Test severity estimator
    estimator = SeverityEstimator()
    
    # Create dummy attention map and image
    attention_map = np.random.rand(224, 224)
    image = np.random.randint(0, 255, (224, 224, 3))
    model_score = 0.65
    
    severity_level, severity_score = estimator.estimate_severity(
        attention_map, 
        image, 
        model_score
    )
    
    print(f"Severity Level: {severity_level}")
    print(f"Severity Score: {severity_score:.3f}")
    print(f"Description: {estimator.get_severity_description(severity_level)}")
    
    # Test neural network head
    severity_head = SeverityHead(input_dim=768)
    features = torch.randn(4, 768)
    scores = severity_head(features)
    print(f"\nSeverity head output shape: {scores.shape}")
    print(f"Sample scores: {scores.squeeze().tolist()}")
