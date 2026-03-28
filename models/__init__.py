"""
KrishiDrishti AI - Model Architecture Module

This module contains the core Vision Transformer architecture and related components
for plant disease classification and severity estimation.

Components:
- vit_model: PlantDiseaseViT for disease classification
- severity_head: Severity estimation modules
- attention_rollout: Explainability mechanisms (import directly when needed)
"""

from .vit_model import PlantDiseaseViT
from .severity_head import SeverityEstimator, SeverityHead

__all__ = [
    'PlantDiseaseViT',
    'SeverityEstimator',
    'SeverityHead'
]

__version__ = '1.0.0'
