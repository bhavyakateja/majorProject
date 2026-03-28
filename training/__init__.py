"""
KrishiDrishti AI - Training Pipeline Module

This module provides the complete training pipeline including dataset handling,
augmentations, training orchestration, and model evaluation.

Components:
- dataset: PlantDiseaseDataset with MixUp/CutMix support
- augmentations: Comprehensive augmentation pipeline
- train: Two-stage training with early stopping
- evaluate: Model evaluation and metrics visualization
"""

from .dataset import PlantDiseaseDataset, CustomCollate
from .augmentations import (
    get_train_transforms,
    get_val_transforms,
    get_inference_transforms,
    TestTimeAugmentation
)
from .train import Trainer, EarlyStopping, LabelSmoothingCrossEntropy
from .evaluate import ModelEvaluator

__all__ = [
    'PlantDiseaseDataset',
    'CustomCollate',
    'get_train_transforms',
    'get_val_transforms',
    'get_inference_transforms',
    'TestTimeAugmentation',
    'Trainer',
    'EarlyStopping',
    'LabelSmoothingCrossEntropy',
    'ModelEvaluator'
]

__version__ = '1.0.0'
