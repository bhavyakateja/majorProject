"""
Vision Transformer Model for Plant Disease Classification
Uses timm library for pretrained ViT architecture
"""

import torch
import torch.nn as nn
import timm
from typing import Tuple, Dict
import warnings


class PlantDiseaseViT(nn.Module):
    """
    Vision Transformer model for plant disease classification with severity estimation
    """
    
    def __init__(
        self, 
        model_name: str = "vit_base_patch16_224",
        num_classes: int = 38,
        pretrained: bool = True,
        dropout_rate: float = 0.1
    ):
        """
        Initialize the Vision Transformer model
        
        Args:
            model_name: Name of the ViT model from timm
            num_classes: Number of disease classes
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate for regularization
        """
        super(PlantDiseaseViT, self).__init__()
        
        # Load pretrained ViT model when available, but fall back gracefully
        try:
            self.vit = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0  # Remove classification head
            )
        except Exception as exc:
            if not pretrained:
                raise

            warnings.warn(
                f"Failed to load pretrained weights for '{model_name}'. "
                f"Falling back to random initialization. Original error: {exc}"
            )
            self.vit = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=0
            )
        
        # Get the feature dimension
        self.feature_dim = self.vit.num_features
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Severity estimation head (regression)
        self.severity_head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )
        
        self.num_classes = num_classes
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Tuple of (disease_logits, severity_score)
        """
        # Extract features from ViT
        features = self.vit(x)
        
        # Disease classification
        disease_logits = self.classifier(features)
        
        # Severity estimation
        severity_score = self.severity_head(features)
        
        return disease_logits, severity_score
    
    def get_attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract attention maps from the model
        
        Args:
            x: Input tensor
            
        Returns:
            Attention maps from all layers
        """
        attention_maps = []
        
        def hook_fn(module, input, output):
            # Output is (batch_size, num_heads, num_patches, num_patches)
            attention_maps.append(output)
        
        # Register hooks on attention layers
        hooks = []
        for block in self.vit.blocks:
            hook = block.attn.register_forward_hook(hook_fn)
            hooks.append(hook)
        
        # Forward pass
        with torch.no_grad():
            _ = self.vit(x)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        return attention_maps
    
    def freeze_backbone(self):
        """Freeze the ViT backbone for linear probing"""
        for param in self.vit.parameters():
            param.requires_grad = False
            
    def unfreeze_backbone(self):
        """Unfreeze the ViT backbone for fine-tuning"""
        for param in self.vit.parameters():
            param.requires_grad = True
    
    def get_trainable_params(self) -> Dict[str, list]:
        """
        Get trainable parameters grouped by backbone and head
        
        Returns:
            Dictionary with 'backbone' and 'head' parameter lists
        """
        backbone_params = []
        head_params = []
        
        for name, param in self.named_parameters():
            if param.requires_grad:
                if 'vit' in name:
                    backbone_params.append(param)
                else:
                    head_params.append(param)
        
        return {
            'backbone': backbone_params,
            'head': head_params
        }


def create_model(
    model_name: str = "vit_base_patch16_224",
    num_classes: int = 38,
    pretrained: bool = True,
    dropout_rate: float = 0.1
) -> PlantDiseaseViT:
    """
    Factory function to create a PlantDiseaseViT model
    
    Args:
        model_name: Name of the ViT model
        num_classes: Number of disease classes
        pretrained: Whether to use pretrained weights
        dropout_rate: Dropout rate
        
    Returns:
        Initialized PlantDiseaseViT model
    """
    model = PlantDiseaseViT(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate
    )
    
    return model


if __name__ == "__main__":
    # Test the model
    model = create_model(num_classes=38)
    
    # Test input
    x = torch.randn(2, 3, 224, 224)
    
    # Forward pass
    disease_logits, severity_score = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Disease logits shape: {disease_logits.shape}")
    print(f"Severity score shape: {severity_score.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
