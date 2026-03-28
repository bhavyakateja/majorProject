"""
Attention Rollout for Vision Transformer
Implements attention visualization for explainability
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Tuple
import matplotlib.pyplot as plt
from matplotlib import cm


class AttentionRollout:
    """
    Implements attention rollout for Vision Transformers
    Creates interpretable attention heatmaps
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize attention rollout
        
        Args:
            model: ViT model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.attention_maps = []
        
    def _register_hooks(self):
        """Register forward hooks to capture attention maps"""
        self.hooks = []
        self.attention_maps = []
        
        def hook_fn(module, input, output):
            # Attention output shape: (batch_size, num_heads, num_patches, num_patches)
            self.attention_maps.append(output.detach().cpu())
        
        # Register hooks on all attention blocks
        for block in self.model.vit.blocks:
            hook = block.attn.attn_drop.register_forward_hook(hook_fn)
            self.hooks.append(hook)
    
    def _remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def generate_rollout(
        self, 
        image: torch.Tensor, 
        start_layer: int = 0,
        discard_ratio: float = 0.9
    ) -> np.ndarray:
        """
        Generate attention rollout for an image
        
        Args:
            image: Input image tensor (1, 3, 224, 224)
            start_layer: Layer to start rollout from
            discard_ratio: Ratio of attention to discard
            
        Returns:
            Attention heatmap (H, W)
        """
        self._register_hooks()
        
        # Forward pass
        with torch.no_grad():
            _ = self.model.vit(image.to(self.device))
        
        self._remove_hooks()
        
        # Process attention maps
        if len(self.attention_maps) == 0:
            raise ValueError("No attention maps captured")
        
        # Get attention matrices
        attention_matrices = []
        for attention in self.attention_maps[start_layer:]:
            # Average over heads: (batch, heads, patches, patches) -> (batch, patches, patches)
            attention = attention.mean(dim=1)
            attention_matrices.append(attention)
        
        # Stack all attention matrices
        attention_matrices = torch.stack(attention_matrices)  # (layers, batch, patches, patches)
        
        # Apply rollout
        batch_size = attention_matrices.shape[1]
        num_patches = attention_matrices.shape[2]
        
        # Initialize with identity
        result = torch.eye(num_patches)
        result = result.unsqueeze(0).repeat(batch_size, 1, 1)
        
        for attention in attention_matrices:
            # Add residual (identity) and normalize
            attention = attention + torch.eye(num_patches).unsqueeze(0)
            attention = attention / attention.sum(dim=-1, keepdim=True)
            
            # Matrix multiplication for rollout
            result = torch.matmul(attention, result)
        
        # Get attention for CLS token (first token)
        attention_rollout = result[:, 0, 1:]  # Exclude CLS token itself
        
        # Reshape to 2D grid (assuming 14x14 patches for 224x224 image with patch size 16)
        grid_size = int(np.sqrt(attention_rollout.shape[1]))
        attention_rollout = attention_rollout.reshape(batch_size, grid_size, grid_size)
        
        # Take first image in batch
        attention_map = attention_rollout[0].numpy()
        
        return attention_map
    
    def create_heatmap_overlay(
        self,
        image: np.ndarray,
        attention_map: np.ndarray,
        alpha: float = 0.5,
        colormap: str = 'jet'
    ) -> np.ndarray:
        """
        Create heatmap overlay on original image
        
        Args:
            image: Original image (H, W, 3) in RGB
            attention_map: Attention heatmap (h, w)
            alpha: Transparency factor
            colormap: Matplotlib colormap name
            
        Returns:
            Overlayed image (H, W, 3)
        """
        # Resize attention map to match image size
        attention_resized = cv2.resize(
            attention_map, 
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize attention map
        attention_normalized = (attention_resized - attention_resized.min()) / \
                              (attention_resized.max() - attention_resized.min() + 1e-8)
        
        # Apply colormap
        cmap = cm.get_cmap(colormap)
        heatmap = cmap(attention_normalized)[:, :, :3]  # Remove alpha channel
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Ensure image is in correct format
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Blend with original image
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlay
    
    def visualize_attention(
        self,
        image: torch.Tensor,
        original_image: np.ndarray,
        save_path: str = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Visualize attention for an image
        
        Args:
            image: Input tensor (1, 3, 224, 224)
            original_image: Original image as numpy array (H, W, 3)
            save_path: Path to save visualization
            
        Returns:
            Tuple of (attention_map, overlay)
        """
        # Generate attention rollout
        attention_map = self.generate_rollout(image)
        
        # Create overlay
        overlay = self.create_heatmap_overlay(original_image, attention_map)
        
        # Save if path provided
        if save_path:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(attention_map, cmap='jet')
            axes[1].set_title('Attention Heatmap')
            axes[1].axis('off')
            
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay')
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        return attention_map, overlay


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNNs
    Alternative visualization method
    """
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Initialize GradCAM
        
        Args:
            model: Neural network model
            target_layer: Layer to extract gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        """Save activations from forward pass"""
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Save gradients from backward pass"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(
        self, 
        input_image: torch.Tensor, 
        target_class: int = None
    ) -> np.ndarray:
        """
        Generate class activation map
        
        Args:
            input_image: Input tensor
            target_class: Target class index (uses predicted class if None)
            
        Returns:
            CAM heatmap
        """
        # Forward pass
        self.model.eval()
        output, _ = self.model(input_image)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward()
        
        # Generate CAM
        gradients = self.gradients.cpu().numpy()[0]
        activations = self.activations.cpu().numpy()[0]
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        cam = cam / (cam.max() + 1e-8)
        
        return cam


def create_attention_visualizer(model: nn.Module, device: str = 'cpu') -> AttentionRollout:
    """
    Factory function to create attention visualizer
    
    Args:
        model: ViT model
        device: Device to run on
        
    Returns:
        AttentionRollout instance
    """
    return AttentionRollout(model, device)


if __name__ == "__main__":
    print("Attention Rollout module loaded successfully")
    print("Use AttentionRollout class to visualize attention maps")
    print("Use GradCAM class for alternative visualization")
