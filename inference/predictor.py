"""
Predictor for Plant Disease Detection
Handles model inference and prediction
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Union
from PIL import Image
import time

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vit_model import create_model
from models.attention_rollout import AttentionRollout
from models.severity_head import SeverityEstimator
from preprocessing.image_preprocessor import ImagePreprocessor
from preprocessing.image_validator import ImageValidator


class PlantDiseasePredictor:
    """
    Complete prediction pipeline for plant disease detection
    """
    
    def __init__(
        self,
        model_path: str,
        class_names: list,
        device: str = 'cuda',
        confidence_threshold: float = 0.5
    ):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model weights
            class_names: List of disease class names
            device: Device to run inference on
            confidence_threshold: Minimum confidence for predictions
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.confidence_threshold = confidence_threshold
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Initialize components
        self.preprocessor = ImagePreprocessor(target_size=(224, 224))
        self.validator = ImageValidator()
        self.attention_rollout = AttentionRollout(self.model, self.device)
        self.severity_estimator = SeverityEstimator()
        
        print(f"Predictor initialized on {self.device}")
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model"""
        # Create model
        model = create_model(
            num_classes=self.num_classes,
            pretrained=False
        )
        
        # Load weights
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print(f"Model loaded from {model_path}")
        else:
            print(f"Warning: Model file not found at {model_path}")
            print("Using randomly initialized model (for demonstration)")
        
        return model.to(self.device)
    
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_attention: bool = True,
        return_all_probs: bool = False
    ) -> Dict:
        """
        Predict disease from image
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            return_attention: Whether to generate attention map
            return_all_probs: Whether to return all class probabilities
            
        Returns:
            Prediction dictionary with disease, confidence, severity, etc.
        """
        start_time = time.time()
        
        # Validate image
        if isinstance(image, str):
            validation_result = self.validator.validate(image)
            if not validation_result.is_valid:
                return {
                    'success': False,
                    'error': validation_result.error_message,
                    'warnings': validation_result.warnings
                }
        
        # Preprocess
        input_tensor, original_image = self.preprocessor.preprocess(
            image, 
            return_original=True
        )
        input_tensor = input_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            disease_logits, severity_score = self.model(input_tensor)
            probabilities = torch.softmax(disease_logits, dim=1)
            
            confidence, predicted_idx = torch.max(probabilities, dim=1)
            confidence = confidence.item()
            predicted_idx = predicted_idx.item()
        
        # Get predicted class
        predicted_class = self.class_names[predicted_idx]
        
        # Check confidence threshold
        is_confident = confidence >= self.confidence_threshold
        
        # Generate attention map
        attention_map = None
        attention_overlay = None
        
        if return_attention:
            try:
                attention_map = self.attention_rollout.generate_rollout(input_tensor)
                attention_overlay = self.attention_rollout.create_heatmap_overlay(
                    original_image,
                    attention_map,
                    alpha=0.5
                )
            except Exception as e:
                print(f"Warning: Failed to generate attention map: {e}")
        
        # Estimate severity
        model_severity = severity_score.item()
        
        if attention_map is not None:
            severity_level, severity_score_final = self.severity_estimator.estimate_severity(
                attention_map,
                original_image,
                model_severity
            )
        else:
            # Use only model's severity prediction
            severity_score_final = model_severity
            if severity_score_final < 0.33:
                severity_level = "Mild"
            elif severity_score_final < 0.66:
                severity_level = "Moderate"
            else:
                severity_level = "Severe"
        
        # Get top-k predictions
        top_k = min(5, self.num_classes)
        top_probs, top_indices = torch.topk(probabilities[0], top_k)
        top_predictions = [
            {
                'class': self.class_names[idx],
                'confidence': prob.item()
            }
            for prob, idx in zip(top_probs, top_indices)
        ]
        
        # Inference time
        inference_time = time.time() - start_time
        
        # Build result
        result = {
            'success': True,
            'disease': predicted_class,
            'confidence': confidence,
            'is_confident': is_confident,
            'severity_level': severity_level,
            'severity_score': severity_score_final,
            'severity_description': self.severity_estimator.get_severity_description(severity_level),
            'top_predictions': top_predictions,
            'inference_time': inference_time,
            'image_shape': original_image.shape
        }
        
        # Optional outputs
        if return_attention and attention_map is not None:
            result['attention_map'] = attention_map
            result['attention_overlay'] = attention_overlay
        
        if return_all_probs:
            result['all_probabilities'] = {
                self.class_names[i]: probabilities[0, i].item()
                for i in range(self.num_classes)
            }
        
        return result
    
    def predict_batch(
        self,
        images: list,
        return_attention: bool = False
    ) -> list:
        """
        Predict disease for multiple images
        
        Args:
            images: List of images
            return_attention: Whether to generate attention maps
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for img in images:
            result = self.predict(img, return_attention=return_attention)
            results.append(result)
        
        return results
    
    def predict_with_tta(
        self,
        image: Union[str, np.ndarray, Image.Image],
        num_augmentations: int = 5
    ) -> Dict:
        """
        Predict with test-time augmentation for improved accuracy
        
        Args:
            image: Input image
            num_augmentations: Number of augmentations to use
            
        Returns:
            Aggregated prediction dictionary
        """
        from training.augmentations import TestTimeAugmentation, get_inference_transforms
        
        # Load and convert image
        if isinstance(image, str):
            pil_image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image.astype(np.uint8))
        else:
            pil_image = image
        
        # Create TTA
        base_transform = get_inference_transforms(224)
        tta = TestTimeAugmentation(base_transform)
        
        # Generate augmented versions
        augmented_tensors = tta(pil_image)[:num_augmentations]
        
        # Predict on each
        all_probs = []
        all_severities = []
        
        with torch.no_grad():
            for tensor in augmented_tensors:
                tensor = tensor.unsqueeze(0).to(self.device)
                disease_logits, severity_score = self.model(tensor)
                probs = torch.softmax(disease_logits, dim=1)
                
                all_probs.append(probs.cpu())
                all_severities.append(severity_score.cpu())
        
        # Aggregate predictions
        avg_probs = torch.stack(all_probs).mean(dim=0)
        avg_severity = torch.stack(all_severities).mean(dim=0)
        
        confidence, predicted_idx = torch.max(avg_probs, dim=1)
        
        # Build result
        result = {
            'success': True,
            'disease': self.class_names[predicted_idx.item()],
            'confidence': confidence.item(),
            'severity_score': avg_severity.item(),
            'tta_enabled': True,
            'num_augmentations': num_augmentations
        }
        
        return result
    
    def get_model_info(self) -> Dict:
        """Get information about loaded model"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold
        }


def create_predictor(
    model_path: str,
    class_names: list,
    device: str = 'cuda'
) -> PlantDiseasePredictor:
    """
    Factory function to create predictor
    
    Args:
        model_path: Path to model weights
        class_names: List of class names
        device: Device to use
        
    Returns:
        PlantDiseasePredictor instance
    """
    return PlantDiseasePredictor(model_path, class_names, device)


if __name__ == "__main__":
    print("Predictor module loaded")
    print("Use PlantDiseasePredictor for inference")
    print("Example: predictor = create_predictor(model_path, class_names)")
